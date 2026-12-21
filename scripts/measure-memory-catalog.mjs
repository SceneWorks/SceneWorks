#!/usr/bin/env node
import { inferenceRevision } from "./lib/inference-provenance.mjs";
// Measure every memory anchor the plan declares for ONE backend on THIS host, committing each
// measurement as it lands so a crash or a cancel loses at most the anchor in flight.
//
// The harness (memory-calibration-harness.mjs, sc-22514) captures exactly one
// `<model>:<tier>:<backend>` anchor per invocation and refuses to run from a dirty checkout. That is
// the invariant this orchestrator keeps: each anchor is captured on a clean HEAD, then the evidence
// is ingested, the anchor store re-derived, its currency stamped, the matrix regenerated, and ALL of
// that committed before the next capture starts. Nothing here can express a second measurement of a
// cell — it only walks the keys the plan already declares.
//
// Per anchor:  capture → check → ingest → PACKAGED_MEMORY_ANCHOR_SOURCES → extract → stamp →
//              matrix → commit.   A failed capture is logged and the loop moves on; a failed
//              post-step is rolled back so the tree is clean again for the next anchor.
//
//   node scripts/measure-memory-catalog.mjs --backend mlx \
//     --adapter target/release/memory-mlx-adapter --inference-repo ../inference \
//     --work-dir /abs/OUTSIDE/the/repo/calib --campaign sc-NNNN [--model sdxl ...] [--anchors a,b]
//     [--skip-current] [--probe-budget-minutes N | video=N[,image=N]]
//     [--dry-run] [--no-commit] [--hf-cache DIR ...]   (--hf-cache is repeatable)
//     [--download-missing]
//
// `--download-missing` (default OFF, sc-22738) fetches the pinned snapshots of every anchor the
// plan would otherwise classify `weights_missing` — and only those — into the FIRST `--hf-cache`
// root, through the Hugging Face CLI (`hf download <repo> --revision <pinned> --include <globs>
// --cache-dir <root>`, falling back to `huggingface-cli`), then classifies the anchor again. One
// download at a time, resumable, `$HF_TOKEN` honoured by the CLI itself; a failed fetch leaves the
// anchor `weights_missing (download failed: …)` and never aborts the walk. `--dry-run
// --download-missing` prints what it would fetch, with the manifest's own byte estimate, and
// fetches nothing.
//
// EVERY probe carries a WALL-CLOCK budget (`--probe-budget-minutes`, defaulted per lane by
// `PROBE_BUDGET_MINUTES`, and raisable per lane — `video=240` — for a run) and is stopped when it
// reaches it, on the terminal status `runtime_budget_exceeded`. It is NOT an exceedance: a run that
// thrashed below the ceiling measured nothing, so no bound is written, the store keeps no trace,
// and the cell classifies `runnable` again on the next `--list` (sc-22738). The walk then moves to
// the NEXT cell — one wedged probe can no longer consume the whole job. A stop names the longest
// completed capture on the stopped cell's OWN backend, the cell that figure was read from, and the
// per-lane flag that raises the budget, because a re-run at the same budget dies at the same second
// and only the operator can tell a wedge from a render that needed longer.
//
// A stopped probe that nevertheless MEASURED a bound keeps it: the guard's footprint hard stop is
// read out of the event log BEFORE the runner's backstop reports, so a bound written at minute 100
// of a 165-minute budget survives a reap that then wedged past the backstop (sc-22738 review).
//
// TWO things can impose that budget, and they are not alternatives:
//   * the footprint guard, on Darwin, via `--max-runtime-seconds` — one more trigger on its ONE
//     stop path, so a runtime stop escalates and censuses exactly as a footprint stop does; and
//   * the RUNNER itself, on every platform, via `probeTimeoutMs` → `run({ timeoutMs })`, which
//     stops the probe's whole process TREE (`stopProcessTree`).
// The guard is Darwin-only by construction (`guardsCapture`; the sampler is `/usr/bin/footprint`),
// so until sc-22738's run 34356681566 the budget reached NO probe on the Windows CUDA lane and one
// cell there ran 19h43m against a 165-minute budget. The runner's bound sits behind the guard's on
// Darwin (`RUNNER_BACKSTOP_GRACE_SECONDS`) so the guard keeps owning the stop it can make.
//
// A cell the store already carries a CURRENT measured lower bound for classifies `exceeded_current`
// and is never scheduled, with or without `--skip-current` (sc-22738): the host has proved it cannot
// finish there under this loader closure, and a re-run could only re-establish the same inequality.
// A bound that has STALED classifies nothing, so the cell is capturable again the moment the loader
// closure it was measured under is no longer the one the pin loads. The MLX adapter's pre-load
// refusal (`memory-mlx-adapter`, `exceeded_bound_capture_refusal_in`) states the SAME contract:
// it refuses a covered request only while the bound is current, and lets a stale-bounded cell
// through to the guarded capture, whose outcome supersedes the bound — a completed capture retires
// it (`extract-memory-anchors.mjs`), a new stop records a new bound at the new closure. Currency is
// this tooling's cue to re-measure and nothing else: production keeps refusing on a stale bound
// until a re-measurement retires it from the store (the runtime never demotes a measurement).
//
// A cell whose PINNED ARTIFACT the production loader refuses classifies `artifact_unsupported`
// (sc-22738): the anchor row carries the engine's own `unsupported:` sentence, nothing is recorded
// or committed, and the run does NOT exit 2 — see `ARTIFACT_UNSUPPORTED`.
//
// `--no-commit` captures and checks each anchor and stops there (status `captured`, raw bundle in
// <work-dir>/captures): the harness refuses complete evidence from a dirty checkout, so the first
// anchor's ingest would leave every later anchor in the same run uncapturable (sc-22724). Ingest a
// retained bundle by hand with the harness, or run without the flag to land it.
import { withMacMetalExecutionLease, metalLeaseChildOptions } from "./lib/apple-metal-lease.mjs";
import process from "node:process";
import path from "node:path";
import os from "node:os";
import { fileURLToPath } from "node:url";
import { spawn } from "node:child_process";
import { readFile, writeFile, mkdir, mkdtemp, cp, rm, realpath, stat, lstat, readlink, readdir, open, symlink } from "node:fs/promises";

import { stripJsoncComments } from "./lib/jsonc.mjs";
import { stripTestOnlyItems } from "./rung4-contract-prerequisites.mjs";
import { projectBuiltinMemoryEvidence, readBuiltinMemoryEvidence } from "./lib/builtin-memory-evidence.mjs";
import { FLUX3_CHECKPOINTS, flux3Conversion as nativeFlux3Conversion, bindResourceCaseInputs } from "./lib/flux3-resource-contract.mjs";
import { hashArtifactInventory, listCachedArtifactFiles } from "./hash-artifact-inventory.mjs";
import { createHash } from "node:crypto";
// ONE spelling of the refusal signature, shared with the arm that records it (sc-22738). The runner
// classifies a failure by it and the harness re-checks the same stderr before writing a bound, so a
// second transcription here would be a way for the two to disagree about what a refusal even is.
import { ENGINES_THAT_ALWAYS_STAGE, logicalCaseId, ltx25ProviderEnvironment, metalSubmissionsIgnored, parseAnchorKey, planAnchor, plannedAnchorStrategy, prepareLtx25CaptureArtifacts, validateRecord } from "./memory-calibration-harness.mjs";
import { calibrationEndpointKeys, calibrationInventory, loadMemoryCatalog, ltx25CalibrationSuffix } from "./lib/memory-catalog.mjs";

export const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
export const PLAN_PATH = "config/memory-calibration-plan.json";
export const MANIFEST_PATH = "config/manifests/builtin.models.jsonc";
export const ADAPTER_LIB_PATH = "crates/sceneworks-memory-adapter/src/lib.rs";
export const PACKAGED_SOURCES_PATH = "crates/sceneworks-core/src/memory_anchor.rs";
export const ANCHOR_STORE_PATH = "config/memory-anchors.json";
export const ANCHOR_LOADER_CONFIG_PATH = "config/anchor-loader-closures.json";
export const PROVIDER_CLOSURE_CONFIG_PATH = "config/inference-provider-closures.json";
/** A well-formed but meaningless key the extractor accepts for a NEW anchor; `--stamp-anchors`
 *  re-derives every key at its record's own revision right after, before anything is committed. */
export const SEED_DIGEST = "0".repeat(64);
/**
 * sc-22738: the ceiling on any ONE file this runner will stage, and the rule behind it.
 *
 * The three `ltx_2_5:*:mlx` anchor commits of the 2026-09-07 rerun each carried the render's
 * selected/reference A/V pair — six `implan-*-{selected_av,reference_av}-*.avbin` files of 165–176 MB,
 * ~1 GB in all — because the receipt copy below took EVERYTHING the harness had written under the
 * campaign prefix. GitHub refused the push. Rendered media never belongs in the evidence tree: the
 * evidence JSON already carries each output's content digest (also in its filename), byte length,
 * geometry and frame count, and the quality metrics computed from it, and the harness verifies the
 * bytes against that receipt at capture and again at ingest (`--source-root`). So the copy keeps the
 * `<session>.log` + `<session>.request.json` pair alone (`receiptDisposition`), and `assertStageable`
 * refuses to `git add` any file over this ceiling with a message that names it. Tooling only: nothing
 * at runtime reads it.
 */
export const MAX_STAGED_FILE_BYTES = 50 * 1024 * 1024;
/** The two receipts a physical MLX session commits, named from its `ims-<20 hex>` session id. */
export const PHYSICAL_RECEIPT_BASENAME = /^ims-[0-9a-f]{20}\.(log|request\.json)$/;

/**
 * What the receipt copy does with one entry the harness left under `<rawLogDir>/<campaignDir>`:
 * `"receipt"` — copied beside the evidence and committed; `"rendered_output"` — left in the work dir,
 * its digest/length/geometry being the evidence. Default-deny: anything that is not one of the two
 * named receipts is a provider output, whatever its extension (`.rgb`, `.avbin`, or a format a later
 * arm invents), so no new media type can slip into a commit by not being listed here.
 */
export function receiptDisposition(name) {
  return PHYSICAL_RECEIPT_BASENAME.test(name) ? "receipt" : "rendered_output";
}

/**
 * Refuse to stage any file over `MAX_STAGED_FILE_BYTES`. Walks directories. Throws through `fail`
 * naming every offender and its size, so a runner that somehow reaches `git add` with a render in
 * hand stops BEFORE the commit exists rather than at the push.
 */
export async function assertStageable(root, relativePaths, ceiling = MAX_STAGED_FILE_BYTES) {
  const oversized = [];
  const visit = async (relative) => {
    const absolute = path.join(root, relative);
    const info = await stat(absolute);
    if (info.isDirectory()) {
      for (const name of await readdir(absolute)) await visit(path.posix.join(relative, name));
      return;
    }
    if (info.size > ceiling) oversized.push(`  ${relative} (${info.size} bytes)`);
  };
  for (const relative of relativePaths) await visit(relative);
  if (oversized.length > 0) {
    fail(
      `refusing to stage ${oversized.length} file(s) over the ${ceiling}-byte (50 MB) staging ceiling. `
      + "Rendered media never enters the evidence tree: the evidence JSON carries its sha256, byte "
      + "length, geometry/frames and quality metrics instead (sc-22738).\n"
      + oversized.join("\n"),
    );
  }
}
export const HARNESS = "scripts/memory-calibration-harness.mjs";

// LTX-2.5 is bound by the harness itself (`--ltx25-snapshot-root`), at the revision it hard-codes.
export const LTX25_REPOSITORY = "SceneWorks/ltx-2.5-mlx";
/** The ONE LTX-2.3 rehost, which the manifest ships to all three platforms (sc-22737). */
export const LTX_2_3_REPOSITORY = "SceneWorks/ltx-2.3-mlx";

/**
 * The three caller-staged SDXL components, as `{ env, repo, arms }` triples. Declared once: every
 * SDXL-family model — and InstantID, which composes the same SDXL base — stages exactly these, and
 * the Rust side declares the same three ids in `candle.rs` `SDXL_COMPONENTS`. `the staged SDXL
 * component env vars agree between the catalog and the candle adapter` proves the two lists agree.
 *
 * sc-22738: `arms` is the LANE the co-requisite is a co-requisite OF, and it is `candle` only.
 * A component is a load requirement of the ENGINE that opens it, not of the model id, so a cell
 * may only be held `weights_missing` on a component its own lane's engine actually reads:
 *
 *   - `candle-gen-sdxl` declares all three on the ordinary snapshot route —
 *     `plain_descriptor()` sets `required_components: pipeline::REQUIRED_COMPONENTS`
 *     (candle-gen-sdxl/src/lib.rs:593), and that table is the three ids
 *     (candle-gen-sdxl/src/pipeline.rs:186-190). `SdxlComponents::from_spec` then `require_component`s
 *     each one at load, so a candle load without them cannot open.
 *   - `mlx-gen-sdxl` declares NONE: `descriptor()` sets `required_components: &[]`
 *     (mlx-gen-sdxl/src/model.rs:167). Its snapshot load (`load` → `load_concrete`,
 *     mlx-gen-sdxl/src/model.rs:345/377) reads the tokenizer and VAE from INSIDE the tier root —
 *     `<root>/tokenizer/`, `<root>/tokenizer_2/`, `<root>/vae/…` (mlx-gen-sdxl/src/loader.rs:8,12,29-30,277,293).
 *     The MLX turnkey rehost is self-contained; it never opens either upstream repo.
 *
 * The one MLX route that DOES require a component is the imported fused LDM checkpoint
 * (`WeightsSource::File`), which requires the caller-staged `ldm_tokenizer` directory
 * (mlx-gen-sdxl/src/model.rs:354-368, registered at mlx-gen-sdxl/src/lib.rs:164/172). That is a
 * community-checkpoint import, not a manifest-shipped tiered rehost, so no anchor this runner
 * measures takes it — and `ldm_tokenizer` is an operator-staged directory, never one of these
 * three hub repos, so it would not be satisfied by them either.
 *
 * The worker's own plan agrees and is derived from exactly those declarations:
 * `attach_required_components` reads the descriptor's `required_components` and takes an early
 * no-op path when it is empty (crates/sceneworks-worker/src/image_jobs/base.rs:6146-6156).
 * Downstream of this runner the split is visible in-repo: the three
 * `SCENEWORKS_SDXL_COMPONENT_*` env vars this table binds are read by the CANDLE adapter binary
 * alone (`crates/sceneworks-memory-adapter/src/bin/candle.rs:102-111`) and by no arm of
 * `bin/mlx.rs`. `the staged SDXL component env vars agree between the catalog and the candle
 * adapter` reads both binaries and reds if that ever stops being true, so an MLX arm that starts
 * binding a component forces this `arms` list to be widened rather than silently diverging.
 */
export const SDXL_COMPONENTS = Object.freeze([
  { env: "SCENEWORKS_SDXL_COMPONENT_TOKENIZER_CLIP_L", repo: "openai/clip-vit-large-patch14", arms: ["candle"] },
  { env: "SCENEWORKS_SDXL_COMPONENT_TOKENIZER_CLIP_BIGG", repo: "laion/CLIP-ViT-bigG-14-laion2B-39B-b160k", arms: ["candle"] },
  { env: "SCENEWORKS_SDXL_COMPONENT_VAE_FP16_FIX", repo: "madebyollin/sdxl-vae-fp16-fix", arms: ["candle"] },
]);

/**
 * The array-shape caller-staged components a `backend` cell must actually resolve — the co-requisites
 * whose own lane engine opens them. A component with no `arms` is required on every lane the family
 * declares (the historical behaviour, and still the right default: a co-requisite is lane-blind
 * unless something is known to make it otherwise).
 *
 * Both sites that walk these components go through here, so `anchorDownloadTargets` keeps naming
 * exactly the repositories `classifyAnchor` probes for the same cell — a component this lane never
 * opens is neither a `weights_missing` reason nor a `--download-missing` fetch.
 */
export function requiredComponentsFor(family, backend, tier) {
  if (!Array.isArray(family?.components)) return [];
  // SW-7100: a component may also be scoped to `tiers` — MiniMax-H3-Image stages MiniMax-H3's text
  // encoder from a DIFFERENT repository at bf16 than at q4/q8. Without a tier, every lane component.
  return family.components.filter(
    (component) =>
      (component.arms ?? [backend]).includes(backend)
      && (tier === undefined || (component.tiers ?? [tier]).includes(tier)),
  );
}

/** The ONE upstream repository all three Iris-3B task routes load from (sc-25690). */
export const IRIS_REPOSITORY = "speridlabs/iris-3b";
/**
 * The generation task's files at the snapshot ROOT — `gen_core_iris::CONFIG_FILE` and
 * `BACKBONE_WEIGHTS_FILE`, exactly the manifest's `iris_3b` download closure.
 */
export const IRIS_GENERATION_FILES = Object.freeze(["config.yaml", "model.safetensors"]);
/**
 * A downstream task export's files inside its folder (`depth/`, `upscaler/`): the fine-tuned
 * backbone, its config (whose `task` section the engine checks) and the shipped empty-prompt
 * conditioning (`gen_core_iris::downstream::EMPTY_PROMPT_FILE`).
 */
export const IRIS_TASK_EXPORT_FILES = Object.freeze([
  "config.yaml", "model.safetensors", "empty_prompt.safetensors",
]);
/**
 * The generation task's caller-staged text encoder, in `SDXL_COMPONENTS`' `{ env, repo }` shape.
 * No `arms`: both engines declare it a required component, so it is a co-requisite on every lane.
 * `files` are what both loaders open in it BY NAME before any shard (the tower config and the
 * tokenizer); the shards themselves are whatever its own index names, which `classifyAnchor` checks
 * for every component root.
 */
export const IRIS_GENERATION_COMPONENTS = Object.freeze([
  {
    env: "SCENEWORKS_IRIS_3B_COMPONENT_TEXT_ENCODER",
    repo: "Qwen/Qwen3-VL-4B-Instruct",
    files: ["config.json", "tokenizer.json", "model.safetensors.index.json"],
  },
]);

/** The pinned Supra2-IMG upstream repository (sc-24217) — `gen_core_checkpoint::supra2::SUPRA2_SOURCE.repo`. */
export const SUPRA2_REPOSITORY = "SupraLabs/Supra2-IMG";
/** The one upstream file the install converts — `gen_core_checkpoint::supra2::SUPRA2_SOURCE`'s only file. */
export const SUPRA2_SOURCE_FILES = Object.freeze(["model_final_ema.pt"]);
/**
 * Supra2's two caller-staged co-requisites (`LoadSpec::components["text_encoder"|"vae"]`), in the
 * `{ env, repo, files }` shape: exactly the files `gen_core_checkpoint::supra2::FLAN_T5_BASE` / `SD_VAE` pin
 * (and the manifest's co-requisite rows download). Both engines require both, so no `arms`.
 */
export const SUPRA2_COMPONENTS = Object.freeze([
  {
    env: "SCENEWORKS_SUPRA2_IMG_COMPONENT_TEXT_ENCODER",
    repo: "google/flan-t5-base",
    files: ["config.json", "model.safetensors", "tokenizer.json"],
  },
  {
    env: "SCENEWORKS_SUPRA2_IMG_COMPONENT_VAE",
    repo: "stabilityai/sd-vae-ft-mse",
    files: ["config.json", "diffusion_pytorch_model.safetensors"],
  },
]);

/**
 * The three main tensor files `candle-gen-sdxl` opens inside a staged SDXL tier root, per tier
 * (sc-22738) — its `main_tensor_paths(root, packed)`, which is the ONE place the packed and dense
 * legs of that engine name different files.
 *
 * WHY THIS IS DECLARED, and it is not belt-and-braces. `resolveArtifactRoot` asks only whether the
 * tier root holds A file, and every SDXL tier root also holds a `config.json` per component. A tier
 * root staged with its JSONs but not its weights therefore classified `runnable`, `--download-missing`
 * skipped it because a runnable anchor is never re-fetched, and the walk paid a real load to
 * discover it: run 34356681566's four Illustrious q4/q8 cells died four seconds in with a bare
 * `The system cannot find the path specified. (os error 3)` — the engine's `safetensors_path_tensor_headers`
 * finds the file absent, falls through to treating the path as a directory, and Windows answers a
 * missing intermediate component with ERROR_PATH_NOT_FOUND and no path in the message.
 *
 * Declaring the files turns that into a named `weights_missing` — which is what it is, a host that
 * does not hold the weights — and, because it IS `weights_missing`, `--download-missing` fetches the
 * tier and the CLI resumes into the partial snapshot. All five members ship all three files at all
 * three tiers (`config/download-pattern-evidence.json`), so nothing that is staged today is demoted.
 */
export const SDXL_TIER_MAIN_TENSORS = Object.freeze({
  q4: [
    "unet/diffusion_pytorch_model.safetensors",
    "text_encoder/model.safetensors",
    "text_encoder_2/model.safetensors",
  ],
  q8: [
    "unet/diffusion_pytorch_model.safetensors",
    "text_encoder/model.safetensors",
    "text_encoder_2/model.safetensors",
  ],
  bf16: [
    "unet/diffusion_pytorch_model.fp16.safetensors",
    "text_encoder/model.fp16.safetensors",
    "text_encoder_2/model.fp16.safetensors",
  ],
});

/**
 * sc-22729. `candle-gen-sdxl`'s `SDXL_ROUTES` pins each route's repository AND revision, and its
 * `path_has_snapshot` matches a staged root against that literal before `SdxlArtifactSeal::capture`
 * will seal a contract. When the pinned revision is not the one this repository ships, no root the
 * manifest can resolve can ever seal — `candle_gen_sdxl::load` errors before reading a weight. That
 * is an INFERENCE-side divergence, not adapter work.
 *
 * NOTHING here is a literal: both halves of the comparison are READ (the engine revision out of the
 * pinned inference checkout, the shipped revision out of the manifest), so the refusal disappears by
 * itself the moment the engine agrees — no edit to this file, and no stale exclusion outliving the
 * fix. The inference-side repair lives on `story/sc-22729-sdxl-route-revisions`.
 */
export const SDXL_ROUTES_PATH = "crates/media/candle-gen/candle-gen-sdxl/src/memory_strategy.rs";

/** `SDXL_ROUTES` as `id → { repository, revision }`. Throws if the table can no longer be read. */
export function parseSdxlRoutes(source) {
  const table = /pub const SDXL_ROUTES: &\[SdxlRoute\] = &\[([\s\S]*?)\n\];/.exec(source);
  if (!table) fail(`${SDXL_ROUTES_PATH} no longer declares a parsable SDXL_ROUTES table`);
  const routes = new Map();
  for (const entry of table[1].matchAll(/SdxlRoute\s*\{([\s\S]*?)\}/g)) {
    const field = (name) => new RegExp(`\\b${name}:\\s*"([^"]+)"`).exec(entry[1])?.[1];
    const [id, repository, revision] = [field("id"), field("repository"), field("revision")];
    if (!id || !repository || !revision) fail(`an SDXL_ROUTES entry declares no id/repository/revision: ${entry[0]}`);
    routes.set(id, { repository, revision });
  }
  if (routes.size === 0) fail(`${SDXL_ROUTES_PATH} declares an empty SDXL_ROUTES table`);
  return routes;
}

/**
 * The engine's route table at `inferenceRepo`, or `null` when no inference checkout is reachable.
 * `null` is NOT a refusal: with nothing to compare against, a cell classifies as it would if the
 * engine agreed, and says so.
 */
export async function readSdxlCandleRoutes(inferenceRepo = process.env.INFERENCE_REPO) {
  if (!inferenceRepo) return null;
  try {
    return parseSdxlRoutes(await readFile(path.join(inferenceRepo, SDXL_ROUTES_PATH), "utf8"));
  } catch (error) {
    if (error.code === "ENOENT" || error.code === "ENOTDIR") return null;
    throw error;
  }
}

export const SDXL_ROUTES_UNCHECKED =
  `no inference checkout (--inference-repo / $INFERENCE_REPO) supplies ${SDXL_ROUTES_PATH}, so the `
  + "engine's route revision was not compared with the shipped one; classified as if the engine agrees";

export const WAN_MLX_LOADER_PATH = "crates/media/mlx-gen/mlx-gen-wan/src/model.rs";

export const WAN_MLX_SEAL_UNCHECKED =
  `no inference checkout (--inference-repo / $INFERENCE_REPO) supplies ${WAN_MLX_LOADER_PATH}, so `
  + "the pinned Wan MLX loaders were not asked which routes seal a memory receipt; classified as if "
  + "every declared route seals one";

/**
 * The provider ids whose `mlx-gen-wan` LOADER seals a memory receipt at this pin (sc-22738).
 *
 * A REGISTERED memory-strategy contract is not a published one. `mlx-gen-wan/src/lib.rs` registers
 * `i2v_memory_strategy::{t2v_14b,i2v_14b}::MEMORY_REGISTRATION` alike, so the source text the
 * anchor loader closure names as the memory-strategy entry point — the file
 * `readDeclaredStrategySupport` reads — is IDENTICAL for the two A14B routes and can never tell
 * them apart. The divergence lives one file over, in the loader: a route whose `load_*` does not
 * call `i2v_memory_strategy::prepare` hands back a generator whose
 * `Generator::memory_strategy_contract()` is `None`, refuses every optimized rung with "has no
 * prepared I2V memory receipt", and opens no request scope. The capture arm then refuses the cell
 * AFTER a multi-minute load ("loaded … exposed no memory-strategy contract"), which is exactly the
 * booked-capture-that-cannot-finish this classifier exists to prevent.
 *
 * Nothing here is a curated list of routes: the sealing call sites name a provider-id const, the
 * const's value is read out of the same file, and a route that starts (or stops) sealing moves the
 * classification on its own at the next pin. It is fail-closed — a `prepare` call whose provider
 * const this file does not define, or a source that seals nothing at all, THROWS rather than
 * reporting "no evidence".
 */
export function parseWanMlxSealedProviders(source, sourcePath = WAN_MLX_LOADER_PATH) {
  const text = stripRustComments(source);
  const sealed = new Set();
  for (const [, constant] of text.matchAll(/\bi2v_memory_strategy::prepare\(\s*spec\s*,\s*(\w+)\s*\)/g)) {
    const declared = new RegExp(`\\bconst\\s+${constant}\\s*:\\s*&str\\s*=\\s*"([^"]+)"`).exec(text);
    if (!declared) {
      return fail(
        `${sourcePath} seals a Wan memory receipt for ${constant}, which this file declares no `
          + "`const … : &str` value for, so the provider id it seals cannot be read. Teach "
          + "parseWanMlxSealedProviders the new shape — an unreadable seal must never be treated as "
          + "'no evidence'.",
      );
    }
    sealed.add(declared[1]);
  }
  if (sealed.size === 0) {
    return fail(
      `${sourcePath} calls i2v_memory_strategy::prepare for no route at all, which no shipped `
        + "revision of mlx-gen-wan does. Either the loaders moved or this parser no longer reads "
        + "them; refusing to report every Wan MLX route as unsealed on a parser failure.",
    );
  }
  return sealed;
}

/**
 * The sealing routes at `inferenceRepo`, or `null` when no inference checkout is reachable. `null`
 * is NOT a refusal — see `WAN_MLX_SEAL_UNCHECKED`.
 */
// Since inference 354b41cc the 5B and A14B loader bodies live in `model/{ti2v,a14b}.rs`
// (`use super::*` keeps the provider-id consts in model.rs), so the seal scan reads whichever
// of the three files the checkout has and parses them as one text. A pre-split checkout still
// parses model.rs alone, and the parser's fail-closed guarantees are unchanged: a seal whose
// const no file declares, or a checkout sealing nothing anywhere, still THROWS.
export const WAN_MLX_LOADER_PATHS = [
  WAN_MLX_LOADER_PATH,
  "crates/media/mlx-gen/mlx-gen-wan/src/model/ti2v.rs",
  "crates/media/mlx-gen/mlx-gen-wan/src/model/a14b.rs",
];

export async function readWanMlxSealedProviders(inferenceRepo = process.env.INFERENCE_REPO) {
  if (!inferenceRepo) return null;
  const sources = [];
  for (const file of WAN_MLX_LOADER_PATHS) {
    try {
      sources.push(await readFile(path.join(inferenceRepo, file), "utf8"));
    } catch (error) {
      if (error.code === "ENOENT" || error.code === "ENOTDIR") continue;
      throw error;
    }
  }
  if (sources.length === 0) return null;
  return parseWanMlxSealedProviders(sources.join("\n"));
}

/** Why the MLX lane cannot capture `provider` at this pin, or `null` when it can. */
export function wanMlxSealGap(provider, sealed) {
  if (sealed.has(provider)) return null;
  return `the pinned mlx-gen-wan loader (${WAN_MLX_LOADER_PATH}) seals no memory receipt for `
    + `${provider}, so the LOADED provider publishes no memory-strategy contract however the `
    + "registry declares one: the capture arm refuses the cell after the load ("
    + `"loaded ${provider} exposed no memory-strategy contract"). The MLX lane cannot measure this `
    + "route at this pin.";
}

/**
 * Why the candle lane cannot route `modelId` today, or `null` when it can.
 *
 * Both revisions are derived: the engine's from `SDXL_ROUTES` at the pinned inference checkout, the
 * shipped one from the manifest download the route's own repository names.
 */
export function sdxlCandleRouteDrift(modelId, tier, routes, models) {
  const route = routes.get(modelId);
  if (!route) {
    return `candle-gen-sdxl's SDXL_ROUTES (${SDXL_ROUTES_PATH}) declares no route ${modelId}, so the `
      + "candle lane has no artifact identity to seal for it";
  }
  const shipped = tierDownload(models, modelId, route.repository, tier).revision;
  if (shipped === route.revision) return null;
  return `candle-gen-sdxl pins route ${modelId} at ${route.revision.slice(0, 8)} `
    + `(${SDXL_ROUTES_PATH} SDXL_ROUTES), but this repository ships ${shipped.slice(0, 8)}; `
    + "path_has_snapshot matches that literal, so no staged root can seal the contract and the load "
    + "fails before any weight is read. The candle lane does not route this model at this pin.";
}

/**
 * sc-22736 (pin 8a65db2a). A plan row may override the lane's default anchor rung only where the
 * provider CONTRACT refuses that rung, and the evidence for the refusal must be DERIVED. Two derived
 * sources already exist — the manifest's `memoryStrategyStructuralExemptions` and the checked-in
 * capability dump's `implementedRungs` — and neither can speak for candle SCAIL-2:
 *
 *   - the manifest key means `StructurallyNotApplicable`, and `candle-gen-scail2` classifies every
 *     non-resident rung as `Missing` (not implemented yet), so an exemption there would be a lie;
 *   - `config/engine-capabilities/capabilities.candle.json` carries no `scail2_14b` contract at all,
 *     because the dump enumerates `ProviderRegistry::memory_contract_surfaces()` and the crate
 *     registers a strategy without a weights-free surface resolver. That is an inference-side gap;
 *     regenerating the dump at this pin (or any pin) would not conjure the surface.
 *
 * So the THIRD derived source is the engine's own declaration, read as source text out of the
 * pinned inference checkout at the path the anchor loader closure already names as that
 * (model, lane)'s memory-strategy entry point — a path that is itself derived at the pin and
 * `--check`ed by `scripts/anchor-loader-closure.mjs`. Nothing here is a curated list of model ids:
 * a provider that grows a dump surface stops consulting this, and a provider that stops declaring
 * the rung as unimplemented moves the requirement on its own.
 *
 * It is fail-closed in both directions. A `strategies:` expression this parser does not recognize
 * THROWS rather than returning "no evidence", so a refactor upstream reds the rule instead of
 * quietly re-admitting every override; and a provider whose declaration is absent yields `null`,
 * which the caller refuses.
 */
const STRATEGY_ENTRY_POINT_RE = /memory_strategy[^/]*\.rs$/;

/** snake_case rung (`staged_residency`) → the Rust `MemoryStrategy` variant (`StagedResidency`). */
function strategyVariant(rung) {
  return rung.split("_").map((part) => part.charAt(0).toUpperCase() + part.slice(1)).join("");
}

function unreadable(sourcePath, detail) {
  return fail(
    `${sourcePath} declares a strategies: field in a shape scripts/measure-memory-catalog.mjs cannot `
      + "read, so it cannot say which rungs the contract implements. Teach parseDeclaredStrategySupport "
      + `the new shape — an unreadable declaration must never be treated as 'no evidence'. (${detail})`,
  );
}

/**
 * Rust source with line and block comments blanked out (newlines kept so offsets and line breaks
 * survive). Every scan below runs over this, because the declarations carry paragraphs of prose that
 * contain `=>`, `MemoryStrategy::…`, braces and quotes, and a scanner that reads them as code is a
 * scanner that reads the wrong arm.
 */
function stripRustComments(source) {
  let out = "";
  let i = 0;
  while (i < source.length) {
    const two = source.slice(i, i + 2);
    if (two === "//") {
      while (i < source.length && source[i] !== "\n") { out += " "; i += 1; }
      continue;
    }
    if (two === "/*") {
      let depth = 0;
      while (i < source.length) {
        if (source.slice(i, i + 2) === "/*") { depth += 1; out += "  "; i += 2; continue; }
        if (source.slice(i, i + 2) === "*/") {
          depth -= 1; out += "  "; i += 2;
          if (depth === 0) break;
          continue;
        }
        out += source[i] === "\n" ? "\n" : " ";
        i += 1;
      }
      continue;
    }
    if (source[i] === '"') {
      out += source[i]; i += 1;
      while (i < source.length && source[i] !== '"') {
        if (source[i] === "\\") { out += source.slice(i, i + 2); i += 2; continue; }
        out += source[i]; i += 1;
      }
      out += source[i] ?? ""; i += 1;
      continue;
    }
    out += source[i]; i += 1;
  }
  return out;
}

/** The text from `start` up to the first depth-0 occurrence of any `stops` character, or `null`. */
function scanTo(source, start, stops) {
  let depth = 0;
  for (let i = start; i < source.length; i += 1) {
    const ch = source[i];
    if (ch === "(" || ch === "[" || ch === "{") depth += 1;
    else if (ch === ")" || ch === "]" || ch === "}") {
      if (depth === 0) return stops.includes(ch) ? source.slice(start, i) : null;
      depth -= 1;
    } else if (depth === 0 && stops.includes(ch)) return source.slice(start, i);
  }
  return null;
}

/** The `{ … }` block that opens at or after `from`, contents only, or `null`. */
function braceBody(source, from) {
  const open = source.indexOf("{", from);
  if (open === -1) return null;
  let depth = 0;
  for (let i = open; i < source.length; i += 1) {
    if (source[i] === "{") depth += 1;
    else if (source[i] === "}") {
      depth -= 1;
      if (depth === 0) return source.slice(open + 1, i);
    }
  }
  return null;
}

/** `MemoryStrategySupport::Variant` (struct-variant payload allowed) as a bare variant name. */
function supportVariant(body, sourcePath) {
  let text = body.trim();
  if (text.startsWith("{")) text = (braceBody(text, 0) ?? "").trim();
  const named = /^MemoryStrategySupport::(\w+)\s*/.exec(text);
  if (!named) return unreadable(sourcePath, `support arm "${body.trim().slice(0, 60)}" names no MemoryStrategySupport variant`);
  const rest = text.slice(named[0].length).trim();
  // `StructurallyNotApplicable { reason: … }` carries a payload; anything else trailing is a shape
  // this parser has not been taught, and guessing at it would invent evidence.
  if (rest !== "" && !(rest.startsWith("{") && braceBody(rest, 0) !== null && rest.slice(rest.lastIndexOf("}") + 1).trim() === "")) {
    return unreadable(sourcePath, `support arm "${body.trim().slice(0, 60)}" carries an expression this parser cannot read`);
  }
  return named[1];
}

/**
 * Whether an `if` condition holds for `variant`: `true`, `false`, or `null` when the source text
 * does not decide it.
 *
 * The conditions that ship are disjunctions of conjunctions over `strategy == MemoryStrategy::X`
 * and non-strategy terms (`candle-gen-sdxl` gates `StagedResidency` on `surface ==
 * SdxlSurface::Bespoke`). A conjunct naming a DIFFERENT variant makes its term statically false, so
 * most rungs still resolve; only the rung the runtime term actually gates comes back `null`.
 */
function evaluateStrategyCondition(condition, variant, bindings = new Map()) {
  let unknown = false;
  for (const term of condition.split("||")) {
    let text = term.trim();
    if (text.startsWith("(") && text.endsWith(")")) text = text.slice(1, -1).trim();
    let termFalse = false;
    let termUnknown = false;
    for (const conjunct of text.split("&&")) {
      const named = /^\s*\(?\s*strategy\s*==\s*MemoryStrategy::(\w+)\s*\)?\s*$/.exec(conjunct);
      if (named) {
        if (named[1] !== variant) termFalse = true;
      } else {
        const flag = /^\s*(!)?\s*(\w+)\s*$/.exec(conjunct);
        const value = flag?.[2] === "true" ? true : flag?.[2] === "false" ? false : bindings.get(flag?.[2]);
        if (typeof value !== "boolean") termUnknown = true;
        else if (flag[1] ? value : !value) termFalse = true;
      }
    }
    if (termFalse) continue;
    if (termUnknown) { unknown = true; continue; }
    return true;
  }
  return unknown ? null : false;
}

/**
 * `match strategy { … }` arms as `{ variants, guarded, support }`, in source order. `variants` is
 * `null` for the `_` catch-all.
 */
function parseMatchArms(armsText, sourcePath) {
  const arms = [];
  let i = 0;
  while (i < armsText.length) {
    if (/\s/.test(armsText[i])) { i += 1; continue; }
    const pattern = scanTo(armsText, i, "=");
    if (pattern === null || armsText[i + pattern.length + 1] !== ">") {
      return unreadable(sourcePath, `match arm near "${armsText.slice(i, i + 60).trim()}" has no => `);
    }
    i += pattern.length + 2;
    while (i < armsText.length && /\s/.test(armsText[i])) i += 1;
    let body;
    if (armsText[i] === "{") {
      const inner = braceBody(armsText, i);
      if (inner === null) return unreadable(sourcePath, "unbalanced match-arm block");
      body = inner;
      i += 1 + inner.length + 1;
      while (i < armsText.length && /[\s,]/.test(armsText[i])) i += 1;
    } else {
      const value = scanTo(armsText, i, ",");
      body = value ?? armsText.slice(i);
      i += body.length + 1;
    }
    const [patterns, ...guard] = pattern.split(/\bif\b/);
    const variants = [];
    let catchAll = false;
    for (const alternative of patterns.split("|")) {
      const text = alternative.trim();
      if (text === "_") { catchAll = true; continue; }
      const variant = /^MemoryStrategy::(\w+)$/.exec(text);
      if (!variant) return unreadable(sourcePath, `match pattern "${text}" is not a MemoryStrategy variant`);
      variants.push(variant[1]);
    }
    arms.push({
      variants: catchAll && variants.length === 0 ? null : variants,
      guarded: guard.length > 0,
      condition: guard.join("if").trim(),
      support: supportVariant(body, sourcePath),
    });
  }
  return arms;
}

/** Comma-separated Rust values; nested calls/blocks remain a single value. */
function rustValues(text) {
  const values = [];
  let rest = text.trim();
  while (rest) {
    const value = scanTo(rest, 0, ",");
    values.push((value ?? rest).trim());
    if (value === null) break;
    rest = rest.slice(value.length + 1).trim();
  }
  return values;
}

/** Follow only file-local helper calls and transparent tail delegation, never execute Rust. */
function declaredStrategyBody(source, value, sourcePath, bindings = new Map(), seen = new Set()) {
  if (/^\s*MemoryStrategy::ALL\b/.test(value)) return { body: value, bindings };
  const call = /^\s*(\w+)\s*\(([\s\S]*)\)\s*$/.exec(value);
  if (!call) return unreadable(sourcePath, "strategies value is neither MemoryStrategy::ALL nor a local helper call");
  const name = call[1];
  if (seen.has(name)) return unreadable(sourcePath, `cyclic strategies helper ${name}`);
  const helper = new RegExp(`\\bfn\\s+${name}\\s*\\(`).exec(source);
  if (!helper) return unreadable(sourcePath, `strategies: calls ${name}(…), which this file does not define`);
  const paramsAt = helper.index + helper[0].length;
  const parameters = scanTo(source, paramsAt, ")");
  const body = braceBody(source, paramsAt);
  if (parameters === null || body === null) return unreadable(sourcePath, `fn ${name} has no readable signature/body`);
  const params = rustValues(parameters);
  const args = rustValues(call[2]);
  if (params.length !== args.length) return unreadable(sourcePath, `fn ${name} argument count does not match its call`);
  const local = new Map();
  params.forEach((parameter, index) => {
    const flag = /^(\w+)\s*:\s*bool$/.exec(parameter);
    if (!flag) return;
    const arg = args[index];
    const known = arg === "true" ? true : arg === "false" ? false : bindings.get(arg);
    // Assignments, shadowing or a mutable borrow defeat constant propagation.
    const changed = new RegExp(`\\blet\\s+(?:mut\\s+)?${flag[1]}\\b|\\b${flag[1]}\\s*=(?![=>])|&\\s*mut\\s+${flag[1]}\\b`);
    if (typeof known === "boolean" && !changed.test(body)) local.set(flag[1], known);
  });
  const next = new Set(seen).add(name);
  const tail = body.trim();
  if (/^\w+\s*\([\s\S]*\)\s*$/.test(tail)) return declaredStrategyBody(source, tail, sourcePath, local, next);
  return { body, bindings: local };
}

/** Find a token at block depth zero; quoted strings cannot manufacture a declaration. */
function topLevelMatches(text, pattern) {
  const matches = [];
  let depth = 0;
  for (let i = 0; i < text.length; i += 1) {
    if (text[i] === '"') {
      for (i += 1; i < text.length && text[i] !== '"'; i += 1) if (text[i] === "\\") i += 1;
      continue;
    }
    if (depth === 0 && (i === 0 || !/\w/.test(text[i - 1]))) {
      const match = pattern.exec(text.slice(i));
      if (match) matches.push({ index: i, match });
    }
    if ("([{".includes(text[i])) depth += 1;
    else if (")]}".includes(text[i])) depth -= 1;
  }
  return matches;
}

function declaredSupportExpression(body, sourcePath) {
  const closure = /\.map\(\s*\|\s*strategy\s*\|\s*/.exec(body);
  if (!closure || !/\bMemoryStrategy::ALL(?:\s*\.\s*(?:into_iter|iter|copied|cloned)\s*\(\s*\))+\s*$/.test(body.slice(0, closure.index))) {
    return unreadable(sourcePath, "no .map(|strategy| …) over MemoryStrategy::ALL");
  }
  const value = body.slice(closure.index + closure[0].length).trimStart();
  let fields;
  let prefix = "";
  if (/^MemoryStrategyCapability\s*\{/.test(value)) {
    fields = braceBody(value, 0);
    const open = value.indexOf("{");
    if (fields === null || !/^\s*,?\s*\)/.test(value.slice(open + fields.length + 2))) {
      return unreadable(sourcePath, "capability literal is followed by an unreadable builder/expression");
    }
  } else if (value.startsWith("{")) {
    const block = braceBody(value, 0);
    if (block === null) return unreadable(sourcePath, "unbalanced capability closure block");
    const literals = topLevelMatches(block, /^MemoryStrategyCapability\s*\{/);
    if (literals.length !== 1) return unreadable(sourcePath, "capability block has no single final MemoryStrategyCapability literal");
    const at = literals[0].index;
    fields = braceBody(block, at);
    const open = block.indexOf("{", at);
    if (fields === null || block.slice(open + fields.length + 2).trim() !== "") {
      return unreadable(sourcePath, "capability literal is not the closure's final value");
    }
    prefix = block.slice(0, at);
  } else return unreadable(sourcePath, "unreadable capability closure value");
  const support = rustValues(fields).filter((field) => /^support\b/.test(field));
  if (support.length !== 1) return unreadable(sourcePath, "capability has no single support field");
  const expression = support[0].replace(/^support\s*:?\s*/, "").trim() || "support";
  if (!/^\w+$/.test(expression)) return expression;
  const declarations = topLevelMatches(prefix, new RegExp(`^let\\s+(mut\\s+)?${expression}\\s*(?::\\s*MemoryStrategySupport\\s*)?=`));
  if (declarations.length !== 1 || declarations[0].match[1]) return unreadable(sourcePath, "support does not name one immutable closure-local binding");
  const binding = declarations[0];
  const start = binding.index + binding.match[0].length;
  const initializer = scanTo(prefix, start, ";");
  if (initializer === null || new RegExp(`\\b${expression}\\b`).test(prefix.slice(start + initializer.length + 1))) {
    return unreadable(sourcePath, "support binding is reassigned, shadowed or used by an unreadable statement");
  }
  return initializer.trim();
}

/**
 * `rung → MemoryStrategySupport` for a provider whose contract declares support over
 * `MemoryStrategy::ALL`, or `null` when the file declares no `strategies:` field at all.
 *
 * Throws when a `strategies:` field IS declared in a shape this parser cannot read: an unrecognized
 * declaration is NOT evidence that a rung is unimplemented.
 *
 * Source-owned declaration shapes read here:
 *
 *   - `strategies: MemoryStrategy::ALL … .map(…)` — the declaration inline in `build_contract`
 *     (`candle-gen-scail2`, `candle-gen-sdxl`, `mlx-gen-krea`, `mlx-gen-z-image`, …);
 *   - `strategies: strategies()` / `strategies(spec)` / `strategies(streamable)` — the SAME
 *     expression hoisted into a file-local helper (`candle-gen-bernini`, both LTX modules, both
 *     MiniMax-H3 modules, both Wan modules). The call is followed to that `fn`'s body; a call whose
 *     helper is not in the file is unreadable, not "no evidence". Transparent local tail
 *     delegation is followed, with only unchanged literal boolean arguments propagated;
 *   - inside the closure, `support:` as either the `if strategy == … { … } else { … }` form or a
 *     `match strategy { … }` with `|`-alternatives, `_`, and guarded arms;
 *   - a block closure with one immutable local support initializer and a final capability literal
 *     using that binding. Parameter-domain statements do not supply or override support evidence.
 *
 * A rung whose FIRST matching arm carries an `if` guard is condition-dependent — `mlx-gen-minimax-h3`
 * declares `BoundedTransformerResidency` `Implemented` only when `streamable` — so asking for it
 * throws unless the local call chain proves its boolean guard. Guessing either way states support as fact when
 * the source text does not decide it.
 */
/**
 * The rung table of a contract built on `MemoryProviderContract::compatibility_default(…)` and
 * nothing else (sc-24217, Candle Supra2-IMG), or `null`.
 *
 * gen-core defines that default as `Resident` -> `Implemented` and every other rung -> `Missing`,
 * so for a memory-strategy entry point that builds the default and never names `strategies` at all
 * (no `strategies:` field, no reassignment, no helper) the table is a fact of the source text. Any
 * other shape — a file that builds the default and then edits its strategies, or one whose contract
 * is assembled elsewhere — yields `null`, never a guess. This source is consulted ONLY to justify a
 * plan row's resident override where the capability dump and `parseDeclaredStrategySupport` both
 * have nothing to say (Candle Supra2 registers a resident-only witness, which the dump does not
 * enumerate, and declares no `strategies:` field); it can never demand an override of a row.
 */
export function compatibilityDefaultSupport(rawSource) {
  const source = stripRustComments(rawSource);
  if (!/\bMemoryProviderContract::compatibility_default\s*\(/.test(source)) return null;
  if (/\bstrategies\b/.test(source)) return null;
  return (rung) => (strategyVariant(rung) === "Resident" ? "Implemented" : "Missing");
}

/** [`compatibilityDefaultSupport`] for one `(modelId, backend)`'s memory-strategy entry point. */
export async function readCompatibilityDefaultSupport(
  modelId,
  backend,
  closures,
  inferenceRepo = process.env.INFERENCE_REPO,
) {
  if (!inferenceRepo) return null;
  const entryPoints = closures.models?.[`${modelId}:${backend}`]?.entryPoints ?? [];
  const entry = entryPoints.find((candidate) => STRATEGY_ENTRY_POINT_RE.test(candidate));
  if (!entry) return null;
  try {
    return compatibilityDefaultSupport(await readFile(path.join(inferenceRepo, entry), "utf8"));
  } catch (error) {
    if (error.code === "ENOENT" || error.code === "ENOTDIR") return null;
    throw error;
  }
}

// A recognized source condition can require a concrete contract surface. This is distinct from
// an unreadable declaration: callers may consult surface evidence, but must not guess support.
export class RuntimeDependentStrategySupport extends Error {}

function readableRuntimeCondition(condition) {
  let depth = 0;
  for (const ch of condition) {
    if (ch === "(") depth += 1;
    else if (ch === ")" && --depth < 0) return false;
  }
  if (depth !== 0) return false;
  const name = "[A-Za-z_]\\w*(?:(?:::|\\.)[A-Za-z_]\\w*)*";
  const comparison = new RegExp(`^${name}\\s*(?:==|!=)\\s*${name}$`);
  return condition.replace(/[()]/g, "").split(/\|\||&&/).every(term => {
    const text = term.trim();
    return /^!?\s*[A-Za-z_]\w*$/.test(text) || comparison.test(text);
  });
}

function stripContractQualifiers(text) {
  return text.replace(/(?:crate::)?(?:mlx_gen|candle_gen|gen_core)::/g, "");
}

function runtimeSupport(reason) {
  return { runtime: true, reason };
}

function structFieldMap(fieldsText, sourcePath, kind, resolveBase = null) {
  const fields = new Map();
  let baseExpr = null;
  for (const entry of rustValues(fieldsText)) {
    const colon = entry.indexOf(":");
    if (colon === -1) {
      if (entry.startsWith("..")) {
        if (!resolveBase) {
          return unreadable(sourcePath, `${kind} uses functional update syntax "..base"`);
        }
        baseExpr = entry.slice(2).trim();
        continue;
      }
      fields.set(entry.trim(), entry.trim());
      continue;
    }
    fields.set(entry.slice(0, colon).trim(), entry.slice(colon + 1).trim());
  }
  if (baseExpr !== null) {
    const baseFields = resolveBase(baseExpr);
    for (const [k, v] of baseFields.entries()) {
      if (!fields.has(k)) fields.set(k, v);
    }
  }
  return fields;
}

function routeEnumSupport(expr, prefix, mapping, runtimeVariants, sourcePath, fieldName) {
  const cleaned = stripContractQualifiers(expr).trim();
  const variantMatch = new RegExp(`^${prefix}::(\\w+)([\\s\\S]*)$`).exec(cleaned);
  if (!variantMatch) return null;
  const variant = variantMatch[1];
  if (Object.hasOwn(mapping, variant)) return mapping[variant];
  if (runtimeVariants.has(variant)) return runtimeSupport(`${fieldName} mode ${variant}`);
  return unreadable(sourcePath, `unrecognised ${prefix}::${variant}`);
}

function parseIfElseRuntimeBranch(expr, prefix, knownVariants, sourcePath, fieldName) {
  let depth = 0;
  let condEnd = -1;
  for (let i = 2; i < expr.length; i += 1) {
    const ch = expr[i];
    if (ch === "(" || ch === "[") depth += 1;
    else if (ch === ")" || ch === "]") depth -= 1;
    else if (ch === "{" && depth === 0) {
      condEnd = i;
      break;
    }
  }
  if (condEnd === -1) return unreadable(sourcePath, `${fieldName}: if with no block`);
  const condition = expr.slice(2, condEnd).trim();
  const thenBody = braceBody(expr, condEnd);
  if (thenBody === null) return unreadable(sourcePath, `${fieldName}: unbalanced then-block`);
  const afterThen = expr.slice(condEnd + 1 + thenBody.length + 1);
  if (!/^\s*else\s*\{/.test(afterThen)) {
    return unreadable(sourcePath, `${fieldName}: if has no plain else block`);
  }
  const elseBody = braceBody(afterThen, 0);
  if (elseBody === null) return unreadable(sourcePath, `${fieldName}: unbalanced else-block`);
  if (!readableRuntimeCondition(condition)) {
    return unreadable(sourcePath, `${fieldName}: unsupported runtime condition "${condition}"`);
  }
  for (const branch of [thenBody, elseBody]) {
    const cleaned = stripContractQualifiers(branch).trim();
    const m = new RegExp(`^${prefix}::(\\w+)`).exec(cleaned);
    if (!m || !knownVariants.has(m[1])) {
      return unreadable(sourcePath, `${fieldName}: unrecognised branch "${cleaned.slice(0, 60)}"`);
    }
  }
  return runtimeSupport(`${fieldName} gated on runtime condition ${condition}`);
}

function isStructLiteralOpen(text, matchIndex) {
  const before = text.slice(Math.max(0, matchIndex - 64), matchIndex).replace(/(?:[A-Za-z_]\w*::)+\s*$/, "").trimEnd();
  if (before.endsWith("->") || /\bstruct$/.test(before) || /\bimpl(?:\s*<[^>]*>)?$/.test(before)) {
    return false;
  }
  return true;
}

function parseRouteMemoryContractSpecs(rawSource, sourcePath) {
  const production = stripRustComments(stripTestOnlyItems(rawSource));
  const specMatcher = /\bRouteMemoryContractSpec\s*\{/g;
  const specs = [];
  const mutatesStagedResidency = /\.staged_residency\s*=/.test(production);
  const overridesStreamable = /\bstreamable_override\s*:/.test(production);

  const resolveSpecBase = (baseExpr, seen = new Set()) => {
    const fnCall = /^(\w+)\s*\(\s*\)$/.exec(baseExpr);
    if (!fnCall) {
      return unreadable(sourcePath, `RouteMemoryContractSpec base "..${baseExpr}" is not a zero-arg file-local helper`);
    }
    const name = fnCall[1];
    if (seen.has(name)) return unreadable(sourcePath, `cyclic RouteMemoryContractSpec helper ${name}`);
    const helper = new RegExp(`\\bfn\\s+${name}\\s*\\(\\s*\\)\\s*->[^{]*RouteMemoryContractSpec\\s*\\{`).exec(production);
    if (!helper) {
      return unreadable(sourcePath, `RouteMemoryContractSpec base "..${name}()" not defined in ${sourcePath}`);
    }
    const helperBody = braceBody(production, helper.index);
    if (helperBody === null) return unreadable(sourcePath, `fn ${name} has unbalanced body`);
    const baseMatch = /\bRouteMemoryContractSpec\s*\{/.exec(helperBody);
    if (!baseMatch) return unreadable(sourcePath, `fn ${name} body has no RouteMemoryContractSpec literal`);
    const baseFieldsText = braceBody(helperBody, baseMatch.index);
    if (baseFieldsText === null) return unreadable(sourcePath, `fn ${name} has unbalanced RouteMemoryContractSpec literal`);
    const next = new Set(seen).add(name);
    return structFieldMap(baseFieldsText, sourcePath, "RouteMemoryContractSpec", (expr) => resolveSpecBase(expr, next));
  };

  const resolveLocalBinding = (expr, beforeText) => {
    if (!/^[a-z_]\w*$/.test(expr)) return expr;
    const fnMatches = [...beforeText.matchAll(/\bfn\s+\w+[^{]*\{/g)];
    const fnScope = fnMatches.length ? beforeText.slice(fnMatches[fnMatches.length - 1].index) : beforeText;
    const decl = new RegExp(`\\blet\\s+${expr}\\s*(?::[^=]+)?=\\s*`).exec(fnScope);
    if (!decl) return expr;
    const initStart = decl.index + decl[0].length;
    const init = scanTo(fnScope, initStart, ";");
    return init ? init.trim() : expr;
  };

  for (let match = specMatcher.exec(production); match; match = specMatcher.exec(production)) {
    if (!isStructLiteralOpen(production, match.index)) continue;
    const fieldsBody = braceBody(production, match.index);
    if (fieldsBody === null) {
      return unreadable(sourcePath, "unbalanced RouteMemoryContractSpec { … }");
    }
    const prefixBeforeSpec = production.slice(0, match.index);
    const fields = structFieldMap(fieldsBody, sourcePath, "RouteMemoryContractSpec", resolveSpecBase);
    for (const fieldName of ["staged_residency", "codec", "attention", "block_stack"]) {
      const val = fields.get(fieldName);
      if (val) fields.set(fieldName, resolveLocalBinding(val, prefixBeforeSpec));
    }
    const residentOnlyRaw = fields.get("resident_only");
    if (residentOnlyRaw !== "true" && residentOnlyRaw !== "false") {
      return unreadable(
        sourcePath,
        `RouteMemoryContractSpec resident_only=${JSON.stringify(residentOnlyRaw)} is neither true nor false`,
      );
    }
    const residentOnly = residentOnlyRaw === "true";

    const resolveStaged = () => {
      if (residentOnly) return "Missing";
      if (mutatesStagedResidency) return runtimeSupport("runtime .staged_residency override");
      const raw = fields.get("staged_residency");
      if (!raw) return unreadable(sourcePath, "RouteMemoryContractSpec omits staged_residency");
      const cleaned = stripContractQualifiers(raw).trim();
      const staticOrRuntime = routeEnumSupport(
        cleaned,
        "RouteStagedResidencyMode",
        {
          Unconditional: "Implemented",
          Unsupported: "Missing",
          StructurallyNotApplicable: "StructurallyNotApplicable",
        },
        new Set([
          "FromResidencySurface",
          "FromResidencySurfaceUnlessAdapters",
          "UnconditionalUnlessAdapters",
          "WhenSpecLoadShape",
          "WhenSequentialAndEagerWithControl",
        ]),
        sourcePath,
        "staged_residency",
      );
      if (staticOrRuntime) return staticOrRuntime;
      if (/^if\b/.test(cleaned)) {
        return parseIfElseRuntimeBranch(
          cleaned,
          "RouteStagedResidencyMode",
          new Set([
            "Unconditional",
            "Unsupported",
            "StructurallyNotApplicable",
            "FromResidencySurface",
            "FromResidencySurfaceUnlessAdapters",
            "UnconditionalUnlessAdapters",
            "WhenSpecLoadShape",
            "WhenSequentialAndEagerWithControl",
          ]),
          sourcePath,
          "staged_residency",
        );
      }
      return unreadable(sourcePath, `unreadable staged_residency "${raw.slice(0, 60)}"`);
    };

    const stagedOutcome = resolveStaged();

    const resolveCodec = () => {
      if (residentOnly) return "Missing";
      const raw = fields.get("codec");
      if (!raw) return unreadable(sourcePath, "RouteMemoryContractSpec omits codec");
      const cleaned = stripContractQualifiers(raw).trim();
      if (/^if\b/.test(cleaned)) {
        return parseIfElseRuntimeBranch(
          cleaned,
          "RouteCodecMemorySpec",
          new Set(["Missing", "DecodeGeometryPolicyOnly", "StructurallyNotApplicable", "TilingSupported"]),
          sourcePath,
          "codec",
        );
      }
      if (/^RouteCodecMemorySpec::TilingSupported\s*\{/.test(cleaned)) {
        const inner = braceBody(cleaned, 0);
        if (inner === null) return unreadable(sourcePath, "unbalanced RouteCodecMemorySpec::TilingSupported");
        const codecFields = structFieldMap(inner, sourcePath, "RouteCodecMemorySpec::TilingSupported");
        const cleanBaseOnly = codecFields.get("clean_base_only");
        const requiresStaged = codecFields.get("requires_staged_residency");
        const absentWhen = codecFields.get("absent_when_component");
        if (
          cleanBaseOnly !== "false" ||
          (requiresStaged !== "false" && stagedOutcome !== "Implemented") ||
          absentWhen !== "None"
        ) {
          return runtimeSupport("codec tiling depends on spec overlays, stage gating, or components");
        }
        return "Implemented";
      }
      const simple = routeEnumSupport(
        cleaned,
        "RouteCodecMemorySpec",
        {
          Missing: "Missing",
          DecodeGeometryPolicyOnly: "Missing",
          StructurallyNotApplicable: "StructurallyNotApplicable",
        },
        new Set(),
        sourcePath,
        "codec",
      );
      if (typeof simple === "string") return simple;
      return unreadable(sourcePath, `unreadable codec "${raw.slice(0, 60)}"`);
    };

    const resolveAttention = () => {
      if (residentOnly) return "Missing";
      const raw = fields.get("attention");
      if (!raw) return unreadable(sourcePath, "RouteMemoryContractSpec omits attention");
      const cleaned = stripContractQualifiers(raw).trim();
      if (/^if\b/.test(cleaned)) {
        return parseIfElseRuntimeBranch(
          cleaned,
          "RouteAttentionMemorySpec",
          new Set(["Missing", "StructurallyNotApplicable", "Chunked"]),
          sourcePath,
          "attention",
        );
      }
      if (/^RouteAttentionMemorySpec::Chunked\s*\{/.test(cleaned)) {
        const inner = braceBody(cleaned, 0);
        if (inner === null) return unreadable(sourcePath, "unbalanced RouteAttentionMemorySpec::Chunked");
        const attnFields = structFieldMap(inner, sourcePath, "RouteAttentionMemorySpec::Chunked");
        const cleanBaseOnly = attnFields.get("clean_base_only");
        const requiresStaged = attnFields.get("requires_staged_residency");
        if (
          cleanBaseOnly !== "false" ||
          (requiresStaged !== "false" && stagedOutcome !== "Implemented")
        ) {
          return runtimeSupport("attention chunking depends on spec overlays or staged residency");
        }
        return "Implemented";
      }
      const simple = routeEnumSupport(
        cleaned,
        "RouteAttentionMemorySpec",
        {
          Missing: "Missing",
          StructurallyNotApplicable: "StructurallyNotApplicable",
        },
        new Set(),
        sourcePath,
        "attention",
      );
      if (typeof simple === "string") return simple;
      return unreadable(sourcePath, `unreadable attention "${raw.slice(0, 60)}"`);
    };

    const resolveBlockStack = () => {
      if (residentOnly) return "Missing";
      const raw = fields.get("block_stack");
      if (!raw) return unreadable(sourcePath, "RouteMemoryContractSpec omits block_stack");
      const cleaned = stripContractQualifiers(raw).trim();
      if (/^if\b/.test(cleaned)) {
        return parseIfElseRuntimeBranch(
          cleaned,
          "RouteBlockStackMemorySpec",
          new Set(["Unsupported", "EagerOnly", "StructurallyNotApplicable", "Streamable", "StreamableWhenMarkerFile"]),
          sourcePath,
          "block_stack",
        );
      }
      const streamableVariant = /^RouteBlockStackMemorySpec::(Streamable|StreamableWhenMarkerFile)\s*\{/.exec(cleaned);
      if (streamableVariant) {
        const inner = braceBody(cleaned, 0);
        if (inner === null) {
          return unreadable(sourcePath, `unbalanced RouteBlockStackMemorySpec::${streamableVariant[1]}`);
        }
        const blkFields = structFieldMap(inner, sourcePath, `RouteBlockStackMemorySpec::${streamableVariant[1]}`);
        const withheld = blkFields.get("withheld_reason");
        if (streamableVariant[1] === "Streamable" && withheld && withheld !== "None") {
          if (/^Some\s*\(/.test(withheld)) return "Missing";
          return runtimeSupport(`block_stack withheld_reason=${withheld}`);
        }
        const reqDeferred = blkFields.get("requires_deferred_materialization");
        const reqSeq = stripContractQualifiers(blkFields.get("requires_sequential_offload") ?? "").trim();
        const overlayPolicy = stripContractQualifiers(blkFields.get("overlay_policy") ?? "").trim();
        const denseOnly = blkFields.get("dense_only");
        if (
          streamableVariant[1] === "StreamableWhenMarkerFile" ||
          overridesStreamable ||
          reqDeferred !== "false" ||
          reqSeq !== "RouteWindowSequentialOffload::None" ||
          overlayPolicy !== "RouteWindowOverlayPolicy::AllowAny" ||
          denseOnly !== "false"
        ) {
          return runtimeSupport("block_stack streamability depends on load_shape, policy, overlays, tier, or runtime facts");
        }
        return "Implemented";
      }
      const simple = routeEnumSupport(
        cleaned,
        "RouteBlockStackMemorySpec",
        {
          Unsupported: "Missing",
          EagerOnly: "Missing",
          StructurallyNotApplicable: "StructurallyNotApplicable",
        },
        new Set(),
        sourcePath,
        "block_stack",
      );
      if (typeof simple === "string") return simple;
      return unreadable(sourcePath, `unreadable block_stack "${raw.slice(0, 60)}"`);
    };

    specs.push({
      resident: "Implemented",
      staged_residency: stagedOutcome,
      bounded_decode: resolveCodec(),
      bounded_attention: resolveAttention(),
      bounded_transformer_residency: resolveBlockStack(),
    });
  }

  if (specs.length === 0) return null;
  return (rung) => {
    const outcomes = specs.map((spec) => spec[rung]);
    const runtime = outcomes.find((o) => typeof o === "object" && o?.runtime);
    if (runtime) {
      throw new RuntimeDependentStrategySupport(
        `${sourcePath} declares ${rung} behind a runtime condition (${runtime.reason}) that depends on selector/runtime facts, `
          + "so its support is not a static source constant.",
      );
    }
    const distinct = new Set(outcomes);
    if (distinct.size !== 1) {
      throw new RuntimeDependentStrategySupport(
        `${sourcePath} declares multiple routes whose ${rung} support differs across route specs (${[...distinct].join(", ")}), `
          + "so its support is behind a runtime condition over route selection.",
      );
    }
    return [...distinct][0];
  };
}

export function parseDeclaredStrategySupport(rawSource, sourcePath) {
  const source = stripRustComments(rawSource);
  const field = /\bstrategies:/.exec(source);
  if (!field) {
    if (/\bRouteMemoryContractSpec\s*\{/.test(source)) {
      return parseRouteMemoryContractSpecs(rawSource, sourcePath);
    }
    return null;
  }
  const valueStart = field.index + field[0].length;
  const value = scanTo(source, valueStart, ",}") ?? source.slice(valueStart);
  const { body, bindings } = declaredStrategyBody(source, value, sourcePath);
  const supportExpr = declaredSupportExpression(body, sourcePath);

  // The `if <condition over strategy> { A } else { B }` form.
  if (/^if\b/.test(supportExpr)) {
    let depth = 0;
    let condEnd = -1;
    for (let i = 2; i < supportExpr.length; i += 1) {
      const ch = supportExpr[i];
      if (ch === "(" || ch === "[") depth += 1;
      else if (ch === ")" || ch === "]") depth -= 1;
      else if (ch === "{" && depth === 0) { condEnd = i; break; }
    }
    if (condEnd === -1) return unreadable(sourcePath, "support: if with no block");
    const condition = supportExpr.slice(2, condEnd);
    const thenBody = braceBody(supportExpr, condEnd);
    if (thenBody === null) return unreadable(sourcePath, "support: if has an unbalanced then-block");
    const afterThen = supportExpr.slice(condEnd + 1 + thenBody.length + 1);
    if (!/^\s*else\s*\{/.test(afterThen)) {
      return unreadable(sourcePath, "support: if has no plain else block (an else-if chain is not read)");
    }
    const elseBody = braceBody(afterThen, 0);
    if (elseBody === null) return unreadable(sourcePath, "support: else has an unbalanced block");
    if (afterThen.slice(afterThen.indexOf("{") + elseBody.length + 2).trim() !== "") {
      return unreadable(sourcePath, "support: if/else is followed by an expression this parser cannot read");
    }
    const thenSupport = supportVariant(thenBody, sourcePath);
    const elseSupport = supportVariant(elseBody, sourcePath);
    return (rung) => {
      const variant = strategyVariant(rung);
      const holds = evaluateStrategyCondition(condition, variant, bindings);
      if (holds === null) {
        if (!readableRuntimeCondition(condition)) return unreadable(sourcePath, "unsupported runtime condition syntax");
        throw new RuntimeDependentStrategySupport(
          `${sourcePath} gates MemoryStrategy::${variant} on a condition that is not about the strategy `
            + "itself, so its support is a runtime value rather than a fact this source text states. Read "
            + "the rung from the engine capability dump instead of guessing which side of the branch holds.",
        );
      }
      return holds ? thenSupport : elseSupport;
    };
  }

  if (/^match\s+strategy\s*\{/.test(supportExpr)) {
    const armsText = braceBody(supportExpr, 0);
    if (armsText === null) return unreadable(sourcePath, "unbalanced match strategy { … }");
    const arms = parseMatchArms(armsText, sourcePath);
    return (rung) => {
      const variant = strategyVariant(rung);
      for (const arm of arms) {
        if (arm.variants !== null && !arm.variants.includes(variant)) continue;
        const holds = arm.guarded ? evaluateStrategyCondition(arm.condition, variant, bindings) : true;
        if (holds === null) {
          if (!readableRuntimeCondition(arm.condition)) return unreadable(sourcePath, "unsupported runtime guard syntax");
          throw new RuntimeDependentStrategySupport(
            `${sourcePath} declares MemoryStrategy::${variant} behind an \`if\` guard, so its support is a `
              + "runtime condition rather than a fact this source text states. Read the rung from the engine "
              + "capability dump instead of guessing which side of the guard holds.",
          );
        }
        if (holds) return arm.support;
      }
      return unreadable(sourcePath, `match strategy { … } has no arm for MemoryStrategy::${variant}`);
    };
  }

  return unreadable(sourcePath, `support: expression "${supportExpr.slice(0, 60)}" is neither the if/else nor the match form`);
}

/**
 * The support declaration for one `(modelId, backend)` from the pinned inference checkout, or `null`
 * when no checkout is reachable, the closure names no memory-strategy entry point, or the file
 * declares no `strategies:` field. `null` is a REFUSAL at every call site, never an assumption.
 */
export async function readDeclaredStrategySupport(
  modelId,
  backend,
  closures,
  inferenceRepo = process.env.INFERENCE_REPO,
) {
  if (!inferenceRepo) return null;
  const entryPoints = closures.models?.[`${modelId}:${backend}`]?.entryPoints ?? [];
  const entry = entryPoints.find((candidate) => STRATEGY_ENTRY_POINT_RE.test(candidate));
  if (!entry) return null;
  let source;
  try {
    source = await readFile(path.join(inferenceRepo, entry), "utf8");
  } catch (error) {
    if (error.code === "ENOENT" || error.code === "ENOTDIR") return null;
    throw error;
  }
  const parsed = parseDeclaredStrategySupport(source, entry);
  if (parsed !== null) return parsed;
  const cleaned = stripRustComments(stripTestOnlyItems(source));
  if (entry.endsWith("/memory_strategy.rs") && /\bmod\s+contract\s*;/.test(cleaned)) {
    const contractEntry = entry.replace(/\.rs$/, "/contract.rs");
    try {
      const contractSource = await readFile(path.join(inferenceRepo, contractEntry), "utf8");
      const contractParsed = parseDeclaredStrategySupport(contractSource, contractEntry);
      if (contractParsed !== null) return contractParsed;
    } catch (error) {
      if (error.code !== "ENOENT" && error.code !== "ENOTDIR") throw error;
    }
  }
  if (/\bcandle_gen_flux::memory_strategy::reference_backbone_contract_spec\s*\(/.test(cleaned)) {
    const fluxEntry = "crates/media/candle-gen/candle-gen-flux/src/memory_strategy.rs";
    const fluxSource = await readFile(path.join(inferenceRepo, fluxEntry), "utf8");
    return parseDeclaredStrategySupport(fluxSource, fluxEntry);
  }
  return null;
}

/**
 * The built-in Qwen-Image-Edit-2511 Lightning distill LoRA (sc-22728). It is NOT a manifest
 * download — the worker fetches it lazily into the HF cache on first use — so its repository,
 * revision and file are pinned in the worker's own source on both lanes
 * (`crates/sceneworks-worker/src/image_jobs/qwen.rs` `QWEN_LIGHTNING_LORA_{REPO,REVISION}` and
 * `image_jobs/qwen_edit_candle.rs` `QWEN_EDIT_CANDLE_LIGHTNING_LORA_*`), and the candle engine
 * refuses any other path by exact suffix (`edit.rs` `is_exact_lightning_path`). The values below are
 * bound to those constants by a test rather than trusted, because a drift here would send the
 * capture at a LoRA the engine will reject after the load.
 */
export const QWEN_EDIT_LIGHTNING_LORA = Object.freeze({
  env: "QWEN_EDIT_LIGHTNING_LORA",
  repo: "lightx2v/Qwen-Image-Edit-2511-Lightning",
  revision: "d74eba145674fd7e31b949324e148e21e7118abd",
  file: "Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors",
});

/**
 * The community LoRA the MiniMax-H3-Image `:lora` regime rows install (SW-F363): a ComfyUI-layout
 * file (`diffusion_model.blocks.*`, fused qkv, no alpha), 155 MB at rank 16 — the inference repo's
 * `minimax-h3-image-community-lora-tanaami` row in `release/real-weight-models.toml`, at the same
 * revision and file. It is not a manifest download: a user installs a LoRA, so the capture is handed
 * its snapshot through its own `SCENEWORKS_MINIMAX_H3_IMAGE_LORA_*` family, exactly as the Qwen edit
 * Lightning distill is. `protocol::MINIMAX_H3_IMAGE_LORA_*` names the same three values and a test
 * binds the two, because a drift would send the capture at a file the arm refuses after the load.
 */
export const MINIMAX_H3_IMAGE_COMMUNITY_LORA = Object.freeze({
  env: "MINIMAX_H3_IMAGE_LORA",
  repo: "syntaxdiffusion/tanaami-style-h3-image-lora",
  revision: "3804b381526a3e537c7961942ba4861a831b2d39",
  file: "tanaami_h3_image_lora_2000.safetensors",
});

/**
 * The second root one plan row needs that the manifest does not ship: a member's `sideArtifact`
 * (keyed by model id — the Qwen edit Lightning distill), else the family's `overlayArtifact` for the
 * overlay the ROW declares (keyed by overlay — SW-F363's `:lora` regime rows). An overlay-free row
 * never resolves an overlay artifact.
 */
export function sideArtifactFor(family, row) {
  const member = family?.sideArtifact?.[row.modelId];
  if (member) return member;
  if (!row.overlay || row.overlay === "none") return undefined;
  return family?.overlayArtifact?.[row.overlay];
}

/**
 * The converter-written marker every SenseNova `_fast` rehost tier subdir carries (sc-22734). Both
 * engines read it by this exact name (`DISTILL_MERGED_MARKER` in `mlx-gen-sensenova` and
 * `candle-gen-sensenova`), and both WITHHOLD the production calibration identity when it is absent —
 * so a `_fast` tier root without it is not a capturable cell, it is a cell whose capture would fail
 * on an identity mismatch after the load. Declared as `requiredTierFiles` on the three `_fast`
 * family rows so `classifyAnchor` refuses it by name.
 */
export const SENSENOVA_DISTILL_MERGED_MARKER = "distill_merged.json";

/**
 * The files the InstantID identity stack must carry, per staged directory (sc-22738).
 *
 * `SCENEWORKS_INSTANTID_WEIGHTS` is a bundle DIRECTORY and `SCENEWORKS_INSTANTID_CONTROLNET` an
 * IdentityNet directory, and the adapter refuses each by name when a file is absent
 * (`lib.rs` `instantid_identity_bundle_at` over `INSTANTID_IDENTITY_BUNDLE_FILES`, and
 * `instantid_controlnet_dir` over `INSTANTID_CONTROLNET_WEIGHT_FILE`). `--list` asked only whether
 * the two directories existed, so a half-staged identity stack classified `runnable` and the
 * capture died on the missing file — the same shape of miss the Qwen Lightning LoRA cost. Bound to
 * those Rust constants by a test rather than restated, so neither list can drift alone.
 */
export const INSTANTID_IDENTITY_BUNDLE_FILES = Object.freeze([
  "ip-adapter.safetensors",
  "scrfd_10g.safetensors",
  "arcface_iresnet100.safetensors",
]);
export const INSTANTID_CONTROLNET_WEIGHT_FILE = "diffusion_pytorch_model.safetensors";

/**
 * The stage-two official refinement LoRA both LTX-2.5 arms attach, relative to the SNAPSHOT root
 * (sc-22738) — `mlx_ltx25.rs` `DEV_ADAPTER` and `candle.rs` `LTX25_DISTILL_LORA_RELATIVE_PATH`,
 * which are the same string and are bound to this one by a test. It sits BESIDE the
 * `<variant>/<tier>` load root rather than inside it, so nothing the tier probe reads can see it.
 */
export const LTX25_DEV_REFINEMENT_LORA = "distilled_lora/ltx-2.5-22b-distilled-lora-450-bf16.safetensors";

/** The stock enhancer co-requisite the MLX LTX-2.5 arm requires beside the load root
 *  (`mlx_ltx25.rs` `load_artifact`); the Candle arm never opens it. */
export const LTX25_ENHANCER_DIR = "enhancer";

/**
 * What `mlx_gen_minimax_h3::model::load` opens in the UPSTREAM snapshot root, at the pinned
 * revision (`crates/media/mlx-gen/mlx-gen-minimax-h3/src/model.rs`), read off the loader rather
 * than guessed from the manifest's download globs.
 *
 * `spec.weights` for BOTH MiniMax entries is the dense `MiniMaxAI/MiniMax-H3` snapshot — only the
 * DiT and (at q4/q8) the text encoder are redirected onto the rehost — and the loader probes these
 * six documents under it before it will build the generator. `FL2VA/audio_vae` carries the audio
 * VAE's constructor arguments, which the repackaged root config does not.
 *
 * sc-22738 declares them because the campaign found the hard way what an undeclared read costs:
 * this host holds a `MiniMaxAI/MiniMax-H3` snapshot with `FL2VA/`, `audio_vae/`, `tokenizer/` and
 * `vae/` and NO `text_encoder/`, `--list` called `minimax_h3:bf16:mlx` runnable, and the booked
 * capture died on `read …/text_encoder: No such file or directory` before it rendered anything.
 */
export const MINIMAX_UPSTREAM_ROOT_FILES = Object.freeze([
  "vae/config.json",
  "audio_vae/config.json",
  "tokenizer/tokenizer.json",
  "FL2VA/audio_vae/config.json",
  "FL2VA/audio_vae/config.yaml",
  "FL2VA/audio_vae/metadata.json",
]);

/**
 * The text encoder's config, wherever the tier puts it.
 *
 * The TE's tier is DERIVED from the DiT's rather than being a free axis (`mlx.rs`
 * `minimax_text_encoder_source`, and the manifest's three `componentId: "text_encoder"`
 * co-requisite rows): `q4`/`q8` stage `<tier>/text_encoder` from the rehost, `bf16` takes the dense
 * `text_encoder/` from the upstream root. So the SAME probe is declared against two different roots
 * depending on the tier — which is exactly what the per-tier form of a required-file declaration is
 * for, and why one flat list could not express it.
 */
export const MINIMAX_TEXT_ENCODER_CONFIG = "text_encoder/config.json";
export const MINIMAX_TEXT_ENCODER_FILES = Object.freeze([
  MINIMAX_TEXT_ENCODER_CONFIG,
  "text_encoder/model.safetensors.index.json",
]);

/**
 * The base and sibling reference DiT paths required by the MLX worker and the
 * reference task. The Candle base lane overrides this declaration because its
 * production loader only opens the base partition for ordinary generation.
 */
export const MINIMAX_TIER_DIT_FILES = Object.freeze([
  "transformer/config.json",
  "transformer_ref/config.json",
]);

/**
 * The files a required-file declaration demands for `tier`.
 *
 * A declaration is either a flat list (every tier needs the same files — the SenseNova `_fast`
 * marker) or a per-tier object `{ all, q4, q8, bf16 }` whose `all` entry applies to every tier and
 * whose tier entry is added on top. Absent is the empty list: a family that declares nothing keeps
 * classifying exactly as it did.
 */
export function requiredFilesFor(declaration, tier) {
  if (!declaration) return [];
  if (Array.isArray(declaration)) return declaration;
  return [...(declaration.all ?? []), ...(declaration[tier] ?? [])];
}

/**
 * One row per provider arm an adapter implements, mirroring `match provider` in
 * crates/sceneworks-memory-adapter/src/bin/{mlx,candle}.rs and the env families the runbook lists
 * under "Adapter environment".
 *
 * `sourceCapture` marks an MLX arm that emits a provider `sourceCapture` fragment. The coupling the
 * harness enforces is BIDIRECTIONAL (`capturePlannedCase`): `--raw-log-dir` without a sourceCapture
 * fails, and a sourceCapture without the raw-log pair fails too. So exactly these arms get
 * `SCENEWORKS_MEMORY_CAPTURE_DIR` + `SCENEWORKS_MEMORY_SOURCE_PATH_PREFIX`, the harness's
 * `--raw-log-dir`/`--source-path-prefix`, `ingest --source-root`, and the receipt copy into the
 * campaign directory — and no other arm gets any of them. The copy takes the `<session>.log` and
 * `<session>.request.json` pair ONLY; the rendered selected/reference outputs the same arms write
 * beside them stay in the work dir (`receiptDisposition`, sc-22738).
 *
 * sc-22738: this used to be spelled `physical`, which conflated the emission with the CURRENCY rule
 * below and so bound the pair to `qwen_image` alone. `crates/.../bin/mlx_ltx25.rs` has emitted a
 * `physical_mlx` sourceCapture since SC-18783 and `required_env`s the capture dir unconditionally
 * (`prepare_source_capture`), so all three `ltx_2_5:*:mlx` captures died on
 * `required environment variable SCENEWORKS_MEMORY_CAPTURE_DIR is not set` — for `bf16` after 883s,
 * because the harness re-hashes the ~90GB LTX-2.5 snapshot before the adapter is ever spawned. The
 * two facts are now two flags, and `every MLX arm that emits a sourceCapture declares it`
 * (measure-memory-catalog.test.mjs) derives the expected set from the adapter sources.
 *
 * `physical` is the narrower CURRENCY rule: the harness demands a validated physical source session
 * before it will call an anchor current, and it scopes that demand to `modelId === "qwen_image"`
 * alone (`requiresPhysicalMlxProvenanceForCurrency`, memory-calibration-harness.mjs), which a test
 * below binds this table to. `physical` therefore implies `sourceCapture`; the reverse does not
 * hold, and LTX-2.5 is the arm that proves it. `physical` is NOT inherited by a sibling family.
 *
 * Rows are keyed by PROVIDER by default; sc-22729 adds MODEL-keyed rows (which must declare their
 * `provider`) for the case where several catalog models ride one engine id. See `familyFor`.
 *
 * `sideArtifact` is a second root a family member needs that the MANIFEST does not ship — today only
 * the Qwen edit Lightning distill LoRA, which the worker fetches lazily at a pinned revision. It is
 * keyed by model id because it belongs to one member of a shared-provider family, not to the family.
 * `overlayArtifact` is the same kind of root keyed by the OVERLAY a plan row declares instead
 * (SW-F363: the community LoRA a `:lora` regime row installs). See `sideArtifactFor`.
 *
 * Rows are keyed by PROVIDER by default; sc-22734 adds MODEL-keyed rows (which must declare their
 * `provider`) for the case where several catalog models ride one engine id but ship their own
 * independently pinned artifacts. See `familyFor`.
 *
 * ## What is NOT in this table, and why that is not a gap (sc-22738)
 *
 * STRICT-CONTROL OVERLAY PROVIDERS — `z_image_control`, `z_image_turbo_control`,
 * `krea_2_turbo_control` and their siblings in `SHIPPED_CONTROL_WEIGHTS`
 * (`crates/sceneworks-core/src/control_weights.rs`) — are engine ids for a base catalog entry
 * loaded WITH a ControlNet attached. They ship no tiered downloads because they are not manifest
 * models at all, so they can never be one of epic 22723 E1's `<modelId>:<tier>:<backend>` cells and
 * `--list` has nothing to ask about them. `config/inference-provider-closures.json` declares four
 * such lanes and those declarations must STAY — production control renders load under the `_control`
 * provider id and their route currency is graded per (backend, provider) — so the closure table and
 * this table are DELIBERATELY not in bijection. `scripts/stale-lane-report.mjs` reports them under
 * their own heading (`shippedControlOverlayProviders`) rather than as "uncapturable".
 *
 * `arms` is bound to the Rust dispatch by `every declared adapter arm is a provider that lane's
 * adapter really dispatches` (scripts/measure-memory-catalog.test.mjs): a declared arm with no
 * `match provider` arm behind it reds, so `no_adapter_arm` is derived from the adapter and not from
 * this table's spelling.
 */
// FLUX3 native tiers are separate packages, not snapshot/<tier> folders. The two
// packed backends deliberately have different conversion IDs (the install contract).
export const FLUX3_REPOSITORY = FLUX3_CHECKPOINTS.flux3_klein.repository;
export const FLUX3_REVISION = FLUX3_CHECKPOINTS.flux3_klein.revision;
export const FLUX3_BASE_REPOSITORY = FLUX3_CHECKPOINTS.flux3_klein_base.repository;
export const FLUX3_BASE_REVISION = FLUX3_CHECKPOINTS.flux3_klein_base.revision;
export function flux3Conversion(backend, tier) {
  if (!["q4", "q8"].includes(tier) || !["candle", "mlx"].includes(backend)) return null;
  return nativeFlux3Conversion(backend, tier);
}

/** Prepare only explicitly declared supplemental cases. Never expands a grid, launches an
 * adapter, writes evidence, or ingests a variant as the cell's plain canonical anchor. */
export async function prepareFlux3ResourceCases(cases, { root }) {
  if (!Array.isArray(cases)) throw new Error("FLUX3 resourceCases must be an explicit array");
  const seen = new Set();
  const prepared = [];
  for (const resourceCase of cases) {
    if (seen.has(resourceCase?.caseId)) throw new Error("duplicate FLUX3 resource case identity");
    seen.add(resourceCase?.caseId);
    try {
      prepared.push({ status: "INPUTS_BOUND", anchorEligible: false, resourceAdmission: "NOT_GRANTED", ...await bindResourceCaseInputs(resourceCase, { root }) });
    } catch (error) {
      prepared.push({ status: "BLOCKED", anchorEligible: false, caseId: resourceCase?.caseId, reason: String(error.message ?? error) });
    }
  }
  return prepared;
}

/** The three tensor components a packed DiT turnkey carries inside each `<tier>/` root. */
export const PACKED_DIT_COMPONENTS = Object.freeze(["text_encoder", "transformer", "vae"]);

export const PROVIDER_FAMILIES = Object.freeze({
  anima_base: {
    env: "ANIMA_BASE", repo: "circlestone-labs/Anima", arms: ["mlx", "candle"],
    layout: "subdir", subdir: "split_files",
    requiredTierFiles: ["diffusion_models/anima-base-v1.0.safetensors",
      "text_encoders/qwen_3_06b_base.safetensors", "vae/qwen_image_vae.safetensors"],
    anima: true,
  },
  moss_image_base: {
    env: "MOSS_IMAGE_BASE", repo: "OpenMOSS-Team/MOSS-Image-Base", arms: ["mlx", "candle"],
    layout: "flat", requiredTensorComponents: ["transformer"],
    components: [{ env: "SCENEWORKS_ADAPTER_COMPONENT_MOSS_SHARED_SNAPSHOT",
      repo: "OpenMOSS-Team/MOSS-Image-SFT", files: ["text_encoder/config.json", "text_encoder/model.safetensors.index.json",
        "text_encoder/model-00001-of-00004.safetensors", "text_encoder/model-00002-of-00004.safetensors",
        "text_encoder/model-00003-of-00004.safetensors", "text_encoder/model-00004-of-00004.safetensors",
        "tokenizer/tokenizer.json", "tokenizer/tokenizer_config.json", "tokenizer/chat_template.jinja",
        "scheduler/scheduler_config.json", "vae/config.json", "vae/diffusion_pytorch_model.safetensors"] }],
  },
  wan2_2_vace_fun_14b: {
    env: "WAN22_VACE_FUN", repo: "linoyts/Wan2.2-VACE-Fun-14B-diffusers", arms: ["mlx", "candle"],
    layout: "flat", vaceFun: true, requiredTensorComponents: ["transformer", "transformer_2"],
  },
  flux3_klein_base: {
    env: "FLUX3_KLEIN", repo: FLUX3_BASE_REPOSITORY, arms: ["mlx", "candle"],
    layout: "flat", flux3: true,
  },
  flux3_klein: {
    env: "FLUX3_KLEIN", repo: FLUX3_REPOSITORY, arms: ["mlx", "candle"],
    layout: "flat", flux3: true,
  },
  qwen_image: {
    env: "QWEN_IMAGE", repo: "SceneWorks/qwen-image-mlx", arms: ["mlx", "candle"],
    sourceCapture: true, physical: true,
  },
  // `z_image_edit` anchors ride this family too (sc-22724): the catalog id is an alias for the
  // Turbo provider driven in `edit_image` mode (worker engines.rs `z_image_edit → z_image_turbo`),
  // and its manifest entry ships the same Turbo tiers, which `tierDownload` resolves by model id.
  // Both Qwen edit catalog ids (`qwen_image_edit_2511` and `..._lightning`) plan this ONE engine
  // provider (worker `qwen.rs` `qwen_edit_engine_id`, `qwen_edit_candle.rs` `QWEN_EDIT_PROVIDER_ID`)
  // and ship the SAME per-tier rehost, which `tierDownload` resolves per model id. The Lightning id
  // additionally loads the pinned distill LoRA, declared as its `sideArtifact` below.
  qwen_image_edit: {
    env: "QWEN_IMAGE_EDIT",
    repo: "SceneWorks/qwen-image-edit-2511-mlx",
    arms: ["mlx", "candle"],
    sideArtifact: { qwen_image_edit_2511_lightning: QWEN_EDIT_LIGHTNING_LORA },
  },
  // SW-6138: every member of these four families packs its text encoder, transformer and VAE
  // as `<tier>/{text_encoder,transformer,vae}/` (verified against the pinned rehosts), and both
  // lanes open all three. Without the declaration a tier root holding only `transformer/` (a
  // fetch that stopped after its first glob, run 46124090866) classified `runnable` and the
  // capture died inside the engine's contract read on the missing encoder (`os error 2`).
  z_image_turbo: { env: "Z_IMAGE", repo: "SceneWorks/z-image-turbo-mlx", arms: ["mlx", "candle"], requiredTensorComponents: PACKED_DIT_COMPONENTS },
  // The undistilled base is a distinct engine provider (`z_image`) with its own artifact family
  // (sc-22724). Never the Turbo env: a base plan satisfied by Turbo weights re-labels Turbo's peaks.
  z_image: { env: "Z_IMAGE_BASE", repo: "SceneWorks/z-image-mlx", arms: ["mlx", "candle"], requiredTensorComponents: PACKED_DIT_COMPONENTS },
  krea_2_turbo: { env: "KREA", repo: "SceneWorks/krea-2-turbo-mlx", arms: ["mlx", "candle"], requiredTensorComponents: PACKED_DIT_COMPONENTS },
  // sc-22735. The UNDISTILLED Krea 2 base is a separate engine provider (`krea_2_raw`) served by
  // the same two crates as Turbo (`mlx-gen-krea` / `candle-gen-krea`) off its OWN tiered rehost, so
  // it gets its own env family: a raw plan satisfied by Turbo weights would re-label Turbo's peaks
  // as the true-CFG base model's, the `z_image` / `z_image_turbo` split for the same reason.
  krea_2_raw: { env: "KREA_RAW", repo: "SceneWorks/krea-2-raw-mlx", arms: ["mlx", "candle"], requiredTensorComponents: PACKED_DIT_COMPONENTS },
  // sc-22729. The SDXL FAMILY: five catalog models the worker routes onto ONE engine id (`sdxl`)
  // on both lanes, each with its own independently pinned tiered rehost. These rows are keyed by
  // MODEL id rather than provider id — `classifyAnchor` prefers a model-keyed family — because the
  // engine id is not an artifact identity: `candle-gen-sdxl` seals a per-route repository and mints
  // a per-route calibration fingerprint, so a `realvisxl` anchor bound to the base-SDXL env family
  // would re-label base SDXL's peaks as the finetune's.
  //
  // `components` are the three caller-staged SDXL corequisites (`tokenizer_clip_l`,
  // `tokenizer_clip_bigg`, `vae_fp16_fix`). `candle-gen-sdxl`'s `validate_shared_component_revisions`
  // REQUIRES all three at exact upstream revisions, so a candle capture stages the same corequisite
  // snapshots the worker's `attach_required_components` stages. The MLX turnkey is self-contained
  // and ignores them, which is why each carries `arms: ["candle"]` (see `SDXL_COMPONENTS`): they are
  // a co-requisite of the CANDLE cell only. Binding them on both lanes was not merely redundant —
  // it made an MLX cell `weights_missing` on a snapshot its engine never opens (sc-22738).
  //
  // `sdxlRoute` marks the members `candle-gen-sdxl` seals through `SDXL_ROUTES`. It is carried by
  // ALL FIVE, not only the two that disagree today: the check is over the engine's declaration, so
  // a future revision drift on any member is caught the same way rather than needing a new entry.
  sdxl: {
    provider: "sdxl", env: "SDXL", repo: "SceneWorks/sdxl-base-mlx", arms: ["mlx", "candle"],
    components: SDXL_COMPONENTS, sdxlRoute: true, requiredTierFiles: SDXL_TIER_MAIN_TENSORS,
  },
  realvisxl: {
    provider: "sdxl", env: "REALVISXL", repo: "SceneWorks/realvisxl-mlx", arms: ["mlx", "candle"],
    components: SDXL_COMPONENTS, sdxlRoute: true, requiredTierFiles: SDXL_TIER_MAIN_TENSORS,
  },
  realvisxl_lightning: {
    provider: "sdxl", env: "REALVISXL_LIGHTNING", repo: "SceneWorks/realvisxl-lightning-mlx",
    arms: ["mlx", "candle"], components: SDXL_COMPONENTS, sdxlRoute: true,
    requiredTierFiles: SDXL_TIER_MAIN_TENSORS,
  },
  // The candle lane routes all five `sdxl` members (`routing/candle.rs` `is_sdxl_family_candle_model`
  // / `SDXL_CONTROL_MODELS`), so all five are DECLARED on both lanes. Whether a member's candle cell
  // is capturable TODAY is a derived fact, not a table entry: `sdxlRoute` asks `sdxlCandleRouteDrift`
  // to compare the engine's own `SDXL_ROUTES` revision with the one the manifest ships. Only the two
  // Illustrious routes disagree at inference c6d6a4db, and only for as long as they disagree.
  illustrious_xl_v1: {
    provider: "sdxl", env: "ILLUSTRIOUS_XL_V1", repo: "SceneWorks/illustrious-xl-v1-mlx",
    arms: ["mlx", "candle"], components: SDXL_COMPONENTS, sdxlRoute: true,
    requiredTierFiles: SDXL_TIER_MAIN_TENSORS,
  },
  illustrious_xl_v2: {
    provider: "sdxl", env: "ILLUSTRIOUS_XL_V2", repo: "SceneWorks/illustrious-xl-v2-mlx",
    arms: ["mlx", "candle"], components: SDXL_COMPONENTS, sdxlRoute: true,
    requiredTierFiles: SDXL_TIER_MAIN_TENSORS,
  },
  // The InstantID backbone IS the plain RealVisXL rehost (`image_jobs/instantid.rs`
  // `INSTANTID_SDXL_REPO`), bound through its own env family so an InstantID plan can never be
  // satisfied by a plain `realvisxl` root and vice versa. `stagedEnv` is the identity stack: the
  // worker fetches it on first use from a pinned repo rather than declaring it as a manifest
  // download, so there is nothing for the harness to resolve — the operator stages it and the
  // capture binds the staged copy through the same env seams the worker reads.
  instantid_realvisxl: {
    provider: "instantid", env: "INSTANTID_REALVISXL", repo: "SceneWorks/realvisxl-mlx", arms: ["mlx", "candle"],
    components: SDXL_COMPONENTS, requiredTierFiles: SDXL_TIER_MAIN_TENSORS,
    // Each staged directory declares the files the adapter opens INSIDE it (sc-22738): a directory
    // that exists but is half-staged is exactly as unloadable as an absent one.
    stagedEnv: [
      { env: "SCENEWORKS_INSTANTID_WEIGHTS", files: INSTANTID_IDENTITY_BUNDLE_FILES },
      { env: "SCENEWORKS_INSTANTID_CONTROLNET", files: [INSTANTID_CONTROLNET_WEIGHT_FILE, "config.json"] },
    ],
  },
  flux2_dev: { env: "FLUX2", repo: "SceneWorks/flux2-dev-mlx", arms: ["mlx", "candle"] },
  // sc-22727. TWO catalog models ride this ONE engine provider id (worker engines.rs:
  // `flux2_klein_9b_kv` declares `engine_id: flux2_klein_9b`), and they load DIFFERENT artifacts.
  // On MLX the engine tells them apart by the snapshot path AND by `LoadSpec::resolved_route`
  // (`KleinArtifactInventory::validate_resolved_route`, mlx-gen-flux2/src/artifact_inventory.rs);
  // on Candle ONLY by the snapshot path — `candle-gen-flux2` never reads `resolved_route`. Either
  // way the artifact is the discriminator, so the family carries a per-modelId override: a KV plan
  // resolved through the base rehost's env would re-label the base checkpoint's peaks as the KV
  // variant's.
  flux2_klein_9b: {
    env: "FLUX2_KLEIN", repo: "SceneWorks/flux2-klein-9b-mlx", arms: ["mlx", "candle"],
    variants: {
      flux2_klein_9b_kv: { env: "FLUX2_KLEIN_KV", repo: "SceneWorks/flux2-klein-9b-kv-mlx" },
    },
  },
  // The FLUX.1 family (sc-22726). `flux_dev`/`flux_schnell` are the two base text-to-image
  // providers; `pulid_flux` is the PuLID-FLUX character route, which loads the SAME
  // `SceneWorks/flux1-dev-mlx` backbone (worker image_jobs/pulid.rs `PULID_FLUX_REPO` and
  // pulid_candle.rs `PULID_CANDLE_FLUX_REPO`) and therefore shares the FLUX1_DEV env family, the
  // way `z_image_edit` shares the Turbo family. Its own manifest entry ships the same three tiers,
  // which `tierDownload` resolves by model id.
  flux1_dev: { env: "FLUX1_DEV", repo: "SceneWorks/flux1-dev-mlx", arms: ["mlx", "candle"] },
  flux1_schnell: { env: "FLUX1_SCHNELL", repo: "SceneWorks/flux1-schnell-mlx", arms: ["mlx", "candle"] },
  pulid_flux: {
    env: "FLUX1_DEV", repo: "SceneWorks/flux1-dev-mlx", arms: ["mlx", "candle"],
    // The identity stack is NOT a manifest download on either lane — the worker fetches it on first
    // use — so the anchor binds the operator's pre-staged bundle instead, through the env var both
    // worker lanes read (`SCENEWORKS_PULID_WEIGHTS`), under its strict Candle reading: a directory
    // already holding all five files (pulid_candle.rs `ensure_pulid_candle_weights`; the MLX lane
    // treats it as the directory to fill and outranks it with the `PULID_*` preset — see
    // `PULID_IDENTITY_BUNDLE_ENV` in the adapter's lib.rs). The list below is the adapter's
    // `PULID_IDENTITY_BUNDLE_FILES`, in the same order: the adapter checkpoint, the EVA tower, and
    // the three face models both engines read out of `face_dir` by name. The test parses lib.rs
    // and asserts the two lists are equal, so neither can drift alone.
    bundle: {
      env: "SCENEWORKS_PULID_WEIGHTS",
      files: [
        "pulid_flux_v0.9.1.safetensors",
        "eva02_clip_l_336.safetensors",
        "scrfd_10g.safetensors",
        "arcface_iresnet100.safetensors",
        "bisenet_parsing.safetensors",
      ],
    },
  },
  // The SD3.5 family (sc-22730). Three DISTINCT engine providers, each with its own tiered rehost
  // and therefore its own env family — unlike `z_image_edit`/`pulid_flux`, none of them is an alias
  // for another's backbone, so serving one from another's artifact would re-label that route's
  // peaks. The catalog model id equals the engine provider id on BOTH lanes (worker engines.rs sets
  // `engine_id == sceneworks_id` for all three), so the anchor key's modelId and the plan row's
  // provider are the same token and `tierDownload` resolves the same manifest entry either way.
  // One `SceneWorks/sd3.5-<route>-mlx` repo serves both lanes at all three tiers.
  sd3_5_large: { env: "SD3_5_LARGE", repo: "SceneWorks/sd3.5-large-mlx", arms: ["mlx", "candle"] },
  sd3_5_large_turbo: { env: "SD3_5_LARGE_TURBO", repo: "SceneWorks/sd3.5-large-turbo-mlx", arms: ["mlx", "candle"] },
  sd3_5_medium: { env: "SD3_5_MEDIUM", repo: "SceneWorks/sd3.5-medium-mlx", arms: ["mlx", "candle"] },
  // The SANA family (sc-22731). Two routes, and the ONE family in this table whose two lanes load
  // DIFFERENT repositories: the MLX lane opens the per-tier SceneWorks turnkey, the Candle lane
  // opens the upstream dense diffusers snapshot at its ROOT (worker `image_jobs/base.rs`
  // `SANA_CANDLE_DIFFUSERS_REPO` / `SANA_SPRINT_CANDLE_DIFFUSERS_REPO`, resolved through
  // `huggingface_pinned_snapshot_dir`, which never descends into a tier sub-directory). That is
  // what `lanes` expresses; `tiered: false` is why the root carries no `<tier>` component.
  sana_1600m: {
    env: "SANA", repo: "SceneWorks/Sana_1600M_1024px_mlx", arms: ["mlx", "candle"],
    lanes: {
      candle: {
        env: "SANA_DENSE",
        repo: "Efficient-Large-Model/Sana_1600M_1024px_diffusers",
        tiered: false,
        includeDotfiles: true,
        requiredTierFiles: [".gitattributes"],
      },
    },
  },
  sana_sprint_1600m: {
    env: "SANA_SPRINT", repo: "SceneWorks/Sana_Sprint_1.6B_1024px_mlx", arms: ["mlx", "candle"],
    lanes: {
      candle: {
        env: "SANA_SPRINT_DENSE",
        repo: "Efficient-Large-Model/Sana_Sprint_1.6B_1024px_diffusers",
        tiered: false,
        includeDotfiles: true,
        requiredTierFiles: [".gitattributes"],
      },
    },
  },
  // MiniMax-H3 (sc-18663; the Candle lane and the reference entry added by sc-22737). ONE engine
  // provider id serves BOTH catalog entries — `mlx-gen-minimax-h3` and `candle-gen-minimax-h3` each
  // register a single `MODEL_ID`, and the two entries are two DiT partitions of it (`transformer/`
  // and `transformer_ref/`) which the engine selects from the CONDITIONING, not from the spec. So
  // one family row keyed on the provider, with the reference entry as a `variants` override.
  //
  // `upstream` is the dense `MiniMaxAI/MiniMax-H3` snapshot the manifest ships as a co-requisite:
  // it is the only tree carrying `vae/`, `audio_vae/`, `tokenizer/` and the `FL2VA/` documents, and
  // BOTH adapters make it the load ROOT while redirecting `transformer/` and `text_encoder/` onto
  // the packed rehost.
  //
  // The candle `bf16` leg of the BASE entry is the one cell that binds no rehost tier at all: the
  // manifest ships `SceneWorks/minimax-h3-mlx` `bf16` as `platforms: ["macos"]`, and the off-Mac
  // dense leg is `MiniMaxAI/MiniMax-H3` `bf16` shipped for `["windows","linux"]` with the weights
  // at the snapshot ROOT. `candle_load_plan` stages nothing for it (`quant.is_some() || is_reference`
  // is false), so declaring the rehost here would report `weights_missing` for a cell that is in
  // fact stageable from the upstream snapshot alone — wrong in the direction that hides work.
  minimax_h3: {
    env: "MINIMAX_H3", repo: "SceneWorks/minimax-h3-mlx", arms: ["mlx", "candle"],
    upstream: {
      env: "MINIMAX_H3_UPSTREAM", repo: "MiniMaxAI/MiniMax-H3",
      // sc-22738: what the load READS in this root, per tier. `bf16` adds the dense text encoder,
      // which is the file this host does not hold and which the classifier called runnable.
      requiredFiles: { all: MINIMAX_UPSTREAM_ROOT_FILES, bf16: MINIMAX_TEXT_ENCODER_FILES },
      requiredTensorComponents: { all: ["vae", "audio_vae"], bf16: ["text_encoder"] },
      rootsLoad: "transformer",
      tierComponents: { q4: ["text_encoder"], q8: ["text_encoder"] },
      inventoryDirs: { all: ["vae", "audio_vae", "tokenizer"], bf16: ["text_encoder"] },
      inventoryFiles: MINIMAX_UPSTREAM_ROOT_FILES.filter(file => file.startsWith("FL2VA/")),
    },
    // The two DiT partitions live in the tier root on every rehost-backed cell, and `q4`/`q8` take
    // the packed text encoder from it as well (`bf16` takes the dense one from upstream above).
    requiredTierFiles: {
      all: MINIMAX_TIER_DIT_FILES,
      q4: MINIMAX_TEXT_ENCODER_FILES,
      q8: MINIMAX_TEXT_ENCODER_FILES,
    },
    requiredTensorComponents: {
      all: ["transformer", "transformer_ref"], q4: ["text_encoder"], q8: ["text_encoder"],
    },
    lanes: {
      // Candle's base task loads only its own DiT; the reference task requires
      // the sibling partition. Do not make a base install require reference weights.
      candle: {
        requiredTierFiles: {
          all: ["transformer/config.json"], q4: MINIMAX_TEXT_ENCODER_FILES, q8: MINIMAX_TEXT_ENCODER_FILES,
        },
        requiredTensorComponents: { all: ["transformer"], q4: ["text_encoder"], q8: ["text_encoder"] },
      },
    },
    artifacts: {
      candle: {
        // The one cell whose tier root IS the upstream snapshot root: everything the load opens is
        // in that flat tree, so the DiT partitions are required THERE. The text encoder and the
        // root documents are already covered by the `upstream` declaration above, which probes the
        // same directory — declaring them twice would only duplicate the reason string.
        bf16: {
          env: "MINIMAX_H3_UPSTREAM", repo: "MiniMaxAI/MiniMax-H3", layout: "flat",
          // `candle-gen-minimax-h3` requires `transformer_ref/` per task (ref2va only), and the
          // upstream dense `MiniMaxAI/MiniMax-H3` snapshot ships only `transformer/config.json`.
          requiredTierFiles: ["transformer/config.json"],
        },
        // q4/q8 are the Candle-native GGML twin (`SceneWorks/minimax-h3-candle`): derived from the
        // manifest's windows/linux rows by `candleTwinRepo` (SW-7285), never declared here.
      },
    },
    // The reference entry stages the tier tree at EVERY tier, on both lanes, because
    // `transformer_ref/` is published only in the rehost — which is why the manifest ships its
    // `bf16` rehost download for `["macos","windows","linux"]` while the base entry's is macOS-only.
    // Dropping the base entry's candle-bf16 override is therefore not a tidy-up: it is the whole
    // difference between the two entries' artifact axes.
    variants: { minimax_h3_ref: { artifacts: undefined, lanes: undefined } },
  },
  // MiniMax-H3-Image (SW-7100, feature SW-F363). The load ROOT on every tier is the upstream
  // `MiniMaxAI/MiniMax-H3-Image` snapshot (`vae_diffusers/`, `tokenizer/`), whose own
  // `transformer_diffusers/` IS the bf16 tier — hence the flat bf16 override bound through the
  // upstream env family. `q8`/`q4` are the `<tier>/` subdirs of the SceneWorks re-host, published at
  // a pinned revision (`SceneWorks/minimax-h3-image-mlx`) and resolved like any other tier row.
  // The text encoder is MiniMax-H3's OWN, at the same tier, from a different repository
  // per tier — the worker's `image_jobs::minimax_h3_image::text_encoder_dir` — so it is a
  // tier-scoped component whose env names the encoder directory itself. Both lanes load the same
  // roots. The text encoder is probed as a directory only: the macOS bf16 row deliberately omits
  // shard 13, so its own index would report a mirror the engine loads as incomplete.
  minimax_h3_image: {
    env: "MINIMAX_H3_IMAGE", repo: "SceneWorks/minimax-h3-image-mlx", arms: ["mlx", "candle"],
    // SW-F363: the `:lora` regime rows install one pinned community LoRA through LoadSpec adapters.
    overlayArtifact: { lora: MINIMAX_H3_IMAGE_COMMUNITY_LORA },
    tiers: {
      bf16: {
        env: "MINIMAX_H3_IMAGE_UPSTREAM", repo: "MiniMaxAI/MiniMax-H3-Image", layout: "flat",
        requiredTierFiles: ["transformer_diffusers/config.json"],
      },
    },
    requiredTierFiles: ["transformer_diffusers/config.json"],
    upstream: {
      env: "MINIMAX_H3_IMAGE_UPSTREAM", repo: "MiniMaxAI/MiniMax-H3-Image",
      requiredFiles: ["vae_diffusers/config.json", "tokenizer/tokenizer.json"],
      // The engine loads from this snapshot root; a q8/q4 tier contributes its DiT as a component.
      rootsLoad: "transformer_diffusers",
    },
    components: [
      {
        env: "SCENEWORKS_MINIMAX_H3_IMAGE_COMPONENT_TEXT_ENCODER", repo: "SceneWorks/minimax-h3-mlx",
        arms: ["mlx"],
        tiers: ["q4", "q8"], subdirByTier: { q4: "q4/text_encoder", q8: "q8/text_encoder" },
      },
      // Off-Mac the packed encoder is MiniMax-H3's Candle-native GGML tier (macOS keeps the MLX one).
      {
        env: "SCENEWORKS_MINIMAX_H3_IMAGE_COMPONENT_TEXT_ENCODER", repo: "SceneWorks/minimax-h3-candle",
        arms: ["candle"],
        tiers: ["q4", "q8"], subdirByTier: { q4: "q4/text_encoder", q8: "q8/text_encoder" },
      },
      {
        env: "SCENEWORKS_MINIMAX_H3_IMAGE_COMPONENT_TEXT_ENCODER", repo: "MiniMaxAI/MiniMax-H3",
        tiers: ["bf16"], subdir: "text_encoder",
      },
    ],
  },
  // The harness prepares and binds the LTX-2.5 snapshot itself (`--ltx25-snapshot-root`), for
  // whichever lane the plan routes: BOTH engine ids below are served from the same public snapshot,
  // and both are declared here because the plan row's `provider` is what selects the family.
  // `requiredSnapshotEntries` (sc-22738) are what each arm opens BESIDE `<variant>/<tier>`: the
  // official stage-two refinement LoRA the dev variant attaches on both lanes, and — MLX only —
  // the stock enhancer co-requisite `load_artifact` demands of every load. Neither is inside the
  // load root, so the snapshot probe above cannot see them; without these an anchor whose planned
  // cases include the dev variant classified `runnable` and failed after the booked session opened.
  //
  // sc-22738: the MLX arm emits a `physical_mlx` sourceCapture on EVERY run (`mlx_ltx25.rs`
  // `prepare_source_capture` → `source_capture`, which persists the canonical selected/reference AV
  // pair under `$SCENEWORKS_MEMORY_CAPTURE_DIR/$SCENEWORKS_MEMORY_SOURCE_PATH_PREFIX`), so it needs
  // exactly the raw-log provenance the Qwen MLX arm needs — but NOT the qwen-only currency receipt
  // rule, which is why this is `sourceCapture` and not `physical`. The candle row below emits none
  // (`candle.rs` has no sourceCapture site), so it must NOT be given the pair: the harness refuses a
  // `--raw-log-dir` whose provider returned no sourceCapture.
  ltx_2_5: {
    ltx25: true, repo: LTX25_REPOSITORY, arms: ["mlx"], sourceCapture: true,
    requiredSnapshotEntries: [
      { path: LTX25_DEV_REFINEMENT_LORA },
      { path: LTX25_ENHANCER_DIR, dir: true },
    ],
  },
  // The Candle arm loads LTX-2.5 under its own engine id (candle.rs `LTX25_ID`, `candle-gen-ltx`
  // `MODEL_25_ID`), so the candle plan rows name `ltx_2_5_distilled` while the anchor key — and
  // therefore the manifest download the snapshot root resolves through — stays `ltx_2_5`.
  ltx_2_5_distilled: {
    ltx25: true, repo: LTX25_REPOSITORY, arms: ["candle"],
    requiredSnapshotEntries: [{ path: LTX25_DEV_REFINEMENT_LORA }],
  },
  // The turnkey still family (sc-22732). Five catalog models over three engine crates, each a plain
  // reference-free text-to-image route with its text encoder, transformer and decoder packed inside
  // the per-tier snapshot — so one root is the whole load and no `upstream` or `bundle` is needed.
  // The engine id equals the catalog model id for all five, so the family key, the plan row's
  // `provider` and the anchor key's modelId are the same token.
  kolors: { env: "KOLORS", repo: "SceneWorks/kolors-mlx", arms: ["mlx", "candle"] },
  ideogram_4_6_dev: {
    env: "IDEOGRAM46", repo: "ideogram-ai/Ideogram-4.6-dev", arms: ["mlx", "candle"],
    ideogram46: true,
  },
  // The original Ideogram family whose tiers do NOT all come from one repository, which is
  // what `tiers` exists for: `q4`/`q8` are the packed `SceneWorks/ideogram-4-mlx` turnkey, and
  // `bf16` is the separate `SceneWorks/ideogram-4` repo at a separate revision (worker
  // `image_jobs/base.rs` `IDEOGRAM_BF16_REPO`, and the manifest's own third `downloads[]` entry).
  // Without the override `tierDownload` would fall back to the packed repo's q4 download — its
  // "any download from this repo" arm — and bind bf16 to the wrong repository AND the wrong
  // revision, which the record's loadability fingerprint is the only place that would ever show.
  // Both Ideogram members share both repositories at both revisions and differ by provider.
  ideogram_4: {
    env: "IDEOGRAM", repo: "SceneWorks/ideogram-4-mlx", arms: ["mlx", "candle"],
    tiers: { bf16: { env: "IDEOGRAM_BF16", repo: "SceneWorks/ideogram-4" } },
  },
  ideogram_4_turbo: {
    env: "IDEOGRAM", repo: "SceneWorks/ideogram-4-mlx", arms: ["mlx", "candle"],
    tiers: { bf16: { env: "IDEOGRAM_BF16", repo: "SceneWorks/ideogram-4" } },
  },
  // Qwen-Image 2.1 (sc-24112): the SPLIT-REPO turnkey, Ideogram's shape with the halves swapped.
  // `q8`/`q4` are the `q8/`/`q4/` subdirs of the SceneWorks re-host, and `bf16` IS the released
  // upstream `Qwen/Qwen-Image-2.1` snapshot at its OWN root (the converter refuses to emit a `bf16/`
  // copy) — hence `layout: "flat"` on that tier alone. Both lanes load the same three roots (the
  // Candle port binds the MLX-packed tiers through `AdaptLinear::linear_detect_gs`), mirroring the
  // worker's `qwen_image_2_1_declared_tier_dir`. The re-host rows are published (sc-24114; @ef03535e… since sc-25909)
  // and resolve like any pinned row; a `pendingArtifact` row would be reported by
  // `resolveArtifactRoot` rather than probed.
  qwen_image_2_1: {
    env: "QWEN_IMAGE_2_1", repo: "SceneWorks/qwen-image-2-1-mlx", arms: ["mlx", "candle"],
    tiers: { bf16: { env: "QWEN_IMAGE_2_1_BF16", repo: "Qwen/Qwen-Image-2.1", layout: "flat" } },
    requiredTensorComponents: ["text_encoder", "transformer", "vae"],
  },
  // Qwen-Image 2.1 Turbo (sc-25907, epic 25899): base's shape over the distilled checkpoint's OWN
  // two repositories and env families, split the way `lens_turbo` is from `lens` — a Turbo plan
  // satisfied by base weights would re-label base's peaks as Turbo's (E10). Its `q8`/`q4` re-host
  // rows are published (sc-25909, @9095dfbb…) and resolve like base's; the `bf16` upstream row is
  // pinned and resolves the same way.
  qwen_image_2_1_turbo: {
    env: "QWEN_IMAGE_2_1_TURBO", repo: "SceneWorks/qwen-image-2-1-turbo-mlx", arms: ["mlx", "candle"],
    tiers: { bf16: { env: "QWEN_IMAGE_2_1_TURBO_BF16", repo: "Qwen/Qwen-Image-2.1-Turbo", layout: "flat" } },
    requiredTensorComponents: ["text_encoder", "transformer", "vae"],
  },
  // The three Iris-3B TASK routes (sc-25690, epic 25678): generation (`iris_3b`), monocular depth
  // (`iris_3b_depth`) and restoration (`iris_3b_restore`). Three engine providers whose catalog ids
  // equal their engine ids, registered by `mlx-gen-iris` and `candle-gen-iris` alike, and three
  // separate fine-tunes shipped in ONE upstream repository at one revision: the generation backbone
  // at the snapshot ROOT, the depth export in `depth/` and the restoration export in `upscaler/`.
  // No route quantizes, so `bf16` is the only tier and no root carries a `<tier>` component —
  // `layout: "flat"` for generation, and `subdir` (the task folder the worker's
  // `resolve_depth_export_dir` / `resolve_restore_export_dir` hand the engine) for the other two.
  //
  // One env family per task, never a shared `IRIS`: the three are different weights, and a depth
  // plan satisfied by the generation backbone would re-label that backbone's peaks as the depth
  // fine-tune's (the engine refuses a wrong-task export in any case).
  //
  // `requiredTierFiles` is each task's whole manifest closure, so a host holding one task's files
  // classifies the other two `weights_missing` by name rather than `runnable` on a snapshot
  // directory that merely exists. `inventoryFiles` is the same closure for the generation root
  // alone: that root is the snapshot root, which ALSO holds `depth/` and `upscaler/` on a host with
  // all three tasks installed, and an inventory over the whole tree would bind the generation
  // cell's artifact identity (and its model-byte figure) to which other tasks happen to be staged.
  //
  // Generation alone loads a text encoder — the pinned Qwen3-VL-4B-Instruct snapshot the manifest
  // ships as a `coRequisite` and the worker stages as `LoadSpec::components["text_encoder"]`
  // (`gen_core_iris::TEXT_ENCODER_COMPONENT`). Depth and restoration run on their export's shipped
  // empty-prompt states and REFUSE a staged text encoder, so they declare none.
  iris_3b: {
    env: "IRIS_3B", repo: IRIS_REPOSITORY, arms: ["mlx", "candle"], layout: "flat",
    components: IRIS_GENERATION_COMPONENTS,
    requiredTierFiles: IRIS_GENERATION_FILES, inventoryFiles: IRIS_GENERATION_FILES,
  },
  iris_3b_depth: {
    env: "IRIS_3B_DEPTH", repo: IRIS_REPOSITORY, arms: ["mlx", "candle"], subdir: "depth",
    requiredTierFiles: IRIS_TASK_EXPORT_FILES,
  },
  iris_3b_restore: {
    env: "IRIS_3B_RESTORE", repo: IRIS_REPOSITORY, arms: ["mlx", "candle"], subdir: "upscaler",
    requiredTierFiles: IRIS_TASK_EXPORT_FILES,
  },
  // Supra2 requires the pinned converted native bundle plus both caller-staged components.
  // The common campaign provisioner builds it in private CPU-only scratch before admission.
  supra2_img: {
    env: "SUPRA2_IMG", repo: SUPRA2_REPOSITORY, arms: ["mlx", "candle"], layout: "flat",
    components: SUPRA2_COMPONENTS,
    requiredTierFiles: SUPRA2_SOURCE_FILES, inventoryFiles: SUPRA2_SOURCE_FILES,
  },
  // The Wan 2.2 family (sc-22736). The FIRST families whose artifact is per (lane, TIER) rather
  // than per lane, which is why `familyArtifact` exists: each route ships a `SceneWorks/…-mlx`
  // rehost on macOS and a separate `SceneWorks/…-candle` rehost on Windows/Linux, and the candle
  // rehosts carry `q4` and `q8` ONLY — the candle dense leg is the upstream `Wan-AI/…-Diffusers`
  // checkpoint, which the manifest pins separately and keeps at the
  // snapshot ROOT rather than under a `bf16/` subtree (`layout: "flat"`).
  //
  // One env family per (route, lane, layout), never one shared `WAN22`: the three routes are three
  // different checkpoints, and a plan for one satisfied by another's weights would re-label its
  // peaks.
  wan2_2_ti2v_5b: {
    // sc-22738: this route's MLX generator publishes a memory-strategy contract only if the
    // pinned `mlx-gen-wan` loader seals its receipt — see `parseWanMlxSealedProviders`.
    wanMlxSeal: true,
    env: "WAN22_TI2V_5B_MLX", repo: "SceneWorks/wan2.2-ti2v-5b-mlx", arms: ["mlx", "candle"],
    artifacts: {
      candle: {
        "*": { env: "WAN22_TI2V_5B_CANDLE", repo: "SceneWorks/wan2.2-ti2v-5b-candle-ggml" },
        bf16: { env: "WAN22_TI2V_5B_DENSE", repo: "Wan-AI/Wan2.2-TI2V-5B-Diffusers", layout: "flat" },
      },
    },
  },
  wan2_2_t2v_14b: {
    // sc-22738: this route's MLX generator publishes a memory-strategy contract only if the
    // pinned `mlx-gen-wan` loader seals its receipt — see `parseWanMlxSealedProviders`.
    wanMlxSeal: true,
    env: "WAN22_T2V_A14B_MLX", repo: "SceneWorks/wan2.2-t2v-a14b-mlx", arms: ["mlx", "candle"],
    artifacts: {
      candle: {
        "*": { env: "WAN22_T2V_A14B_CANDLE", repo: "SceneWorks/wan2.2-t2v-a14b-candle-ggml" },
        bf16: { env: "WAN22_T2V_A14B_DENSE", repo: "Wan-AI/Wan2.2-T2V-A14B-Diffusers", layout: "flat" },
      },
    },
  },
  wan2_2_i2v_14b: {
    // sc-22738: this route's MLX generator publishes a memory-strategy contract only if the
    // pinned `mlx-gen-wan` loader seals its receipt — see `parseWanMlxSealedProviders`.
    wanMlxSeal: true,
    env: "WAN22_I2V_A14B_MLX", repo: "SceneWorks/wan2.2-i2v-a14b-mlx", arms: ["mlx", "candle"],
    artifacts: {
      candle: {
        "*": { env: "WAN22_I2V_A14B_CANDLE", repo: "SceneWorks/wan2.2-i2v-a14b-candle-ggml" },
        bf16: { env: "WAN22_I2V_A14B_DENSE", repo: "Wan-AI/Wan2.2-I2V-A14B-Diffusers", layout: "flat" },
      },
    },
  },
  // SCAIL-2 (sc-22736) is the opposite shape and the reason `artifacts` is an override rather than
  // the rule: the manifest ships ONE `SceneWorks/scail2-mlx` repository, with all three tiers, on
  // `platforms: ["macos", "windows", "linux"]`, and BOTH engine lanes open that same per-tier
  // turnkey — which is exactly why the two lanes' calibration identities carry a backend token.
  scail2_14b: { env: "SCAIL2", repo: "SceneWorks/scail2-mlx", arms: ["mlx", "candle"] },
  // LTX-2.3 (sc-22737). Like LTX-2.5 above, the Candle arm loads this family under its OWN engine
  // id (`candle-gen-ltx`'s distilled `MODEL_ID`, spelled `ltx_2_3_distilled` in candle.rs), so the
  // Candle plan rows name that provider while the anchor key — and therefore the manifest download
  // the root resolves through — stays `ltx_2_3`. Both rows point at the ONE rehost the manifest
  // ships for all three platforms.
  //
  // BOTH lanes bind the DENSE GEMMA text encoder, which is a sibling directory of the same
  // snapshot rather than a separate repository (`SCENEWORKS_LTX_TEXT_ENCODER_ROOT`, validated by
  // BOTH adapters against `<snapshot>/gemma` — `mlx.rs#ltx_load_spec` and the candle twin). That
  // is what `siblingRoots` declares — see its use in `describeAnchor`.
  //
  // sc-22738: the MLX row was declared WITHOUT it, on the belief that only the Candle arm read the
  // root. `mlx.rs#ltx_load_spec` has required `SCENEWORKS_LTX_TEXT_ENCODER_ROOT` since sc-18808
  // landed the video arm, so all three booked `ltx_2_3:*:mlx` captures died on
  // `required environment variable SCENEWORKS_LTX_TEXT_ENCODER_ROOT is not set` — after the tier
  // root had already been probed and the capture scheduled. `every SCENEWORKS_LTX_* root the
  // adapters require is bound by the LTX-2.3 rows` (measure-memory-catalog.test.mjs) now derives
  // the requirement from the adapter sources, so neither row can drift from its arm again.
  //
  // The resolution is PRODUCTION's own: `video_jobs/ltx.rs#bundled_ltx_gemma_dir` takes the
  // selected tier dir's parent snapshot and joins `gemma`, which is exactly
  // `path.dirname(resolved.root)/gemma` here. Production additionally honors a `$LTX_GEMMA_DIR`
  // override and, failing that, scans SIBLING snapshot revisions (sc-14377) — neither is mirrored,
  // and deliberately: both adapters snapshot-validate the text-encoder root against the SAME
  // repository AND revision as the tier root, so a cross-revision or operator-overridden gemma is
  // refused by the arm. The mirrored branch is the only one a capture can use.
  //
  // There is no `ltx_2_3:bf16:candle` cell, and its absence is a ROUTING fact rather than an
  // omission: the manifest ships LTX-2.3's `bf16` download as `platforms: ["macos"]`, and the
  // worker's own Candle tier resolver
  // (`video_jobs/candle.rs#candle_ltx_bundle_tier_across_revisions`) returns `None` for
  // `CandleLtxTier::Bf16`. `measure-memory-catalog.test.mjs` asserts that exemption against BOTH
  // of those sources, so it cannot outlive either reason.
  ltx_2_3: {
    env: "LTX", repo: LTX_2_3_REPOSITORY, arms: ["mlx"],
    siblingRoots: [{ env: "LTX_TEXT_ENCODER", dir: "gemma" }],
  },
  ltx_2_3_distilled: {
    env: "LTX", repo: LTX_2_3_REPOSITORY, arms: ["candle"],
    requiredTierFiles: ["transformer.safetensors", "quantize_config.json", "connector.safetensors",
      "vae_decoder.safetensors", "vae_encoder.safetensors", "upsampler.safetensors",
      "audio_vae.safetensors", "vocoder.safetensors"],
    siblingRoots: [{ env: "LTX_TEXT_ENCODER", dir: "gemma" }],
  },
  // sc-22734. The SenseNova-U1 FAMILY: catalog models the worker routes onto TWO engine ids on
  // both lanes — `sensenova_u1_8b` (the 50-step quality path) and `sensenova_u1_8b_fast` (the
  // 8-step distill). SW-F408 retired the U1 8B base and Infographic V2 catalog ids; Infographic V3
  // and its distilled twin remain, riding those two engine ids.
  //
  // These rows are keyed by MODEL id rather than provider id — `familyFor` prefers a model-keyed
  // row that declares the plan's provider — because the engine id is NOT the artifact identity
  // here. The models ship INDEPENDENTLY PINNED tiered rehosts (one repository and revision
  // each), and both engines mint a per-ROUTE calibration fingerprint, so an infographic anchor
  // bound to the base SenseNova env family would load base weights and re-label base SenseNova's
  // peaks as the finetune's. A provider-keyed table cannot express that: it has one repo per engine
  // id, and `tierDownload` would be asked for a base-repo download the finetune's manifest entry
  // does not ship.
  sensenova_u1_8b_infographic_v3: {
    validateTierWeights: true,
    provider: "sensenova_u1_8b", env: "SENSENOVA_U1_8B_INFOGRAPHIC_V3",
    repo: "SceneWorks/sensenova-u1-8b-infographic-v3-mlx", arms: ["mlx", "candle"],
  },
  sensenova_u1_8b_infographic_v3_fast: {
    validateTierWeights: true,
    requiredTierFiles: [SENSENOVA_DISTILL_MERGED_MARKER],
    provider: "sensenova_u1_8b_fast", env: "SENSENOVA_U1_8B_INFOGRAPHIC_V3_FAST",
    repo: "SceneWorks/sensenova-u1-8b-infographic-v3-fast-mlx", arms: ["mlx", "candle"],
  },
});

/**
 * The family row that serves one anchor.
 *
 * The default key is the PROVIDER, so a catalog alias rides its engine's row (`z_image_edit` on
 * `z_image_turbo`) and a lane-specific engine id keeps selecting the family (LTX-2.5's two ids).
 * sc-22729 and sc-22734 add the inverse case: several catalog models on ONE engine id, each with its own
 * artifact family. A MODEL-keyed row wins for those — but ONLY when it declares the provider it
 * belongs to and that provider is the one the plan named, so a model-keyed row can never capture
 * an anchor that some other engine serves.
 */
export function familyFor(modelId, provider, families = PROVIDER_FAMILIES) {
  // Model-keyed resolution — and the provider-keyed `variants` override (sc-22727's FLUX.2 klein
  // pair) — both live in `providerFamily`, so this is a single delegation.
  return providerFamily(provider, modelId, families);
}

export function fail(message) {
  throw new Error(message);
}

/**
 * The artifact family one anchor binds: the provider's row, with any per-modelId override applied.
 * A provider that serves several catalog models from ONE registry id (sc-22727's two klein models)
 * declares the divergent members under `variants`; everything else is the row itself.
 */
export function providerFamily(provider, modelId, families = PROVIDER_FAMILIES) {
  // sc-22729/sc-22734's MODEL-keyed rows win first, but ONLY when the row declares the provider it belongs
  // to and that provider is the one the plan named — so a model-keyed row can never capture an
  // anchor some other engine serves.
  const scoped = families[modelId];
  if (scoped?.provider !== undefined && scoped.provider === provider) return scoped;
  const family = families[provider];
  if (!family) return undefined;
  const variant = family.variants?.[modelId];
  return variant ? { ...family, ...variant, variants: undefined } : family;
}

export function anchorParts(key) {
  try {
    return parseAnchorKey(key);
  } catch {
    fail(`not an anchor key: ${key}`);
  }
}

/**
 * The plan key a RECORD (or a store row) answers for: its cell, plus the regime it was captured as
 * (`target.anchorRegime`, SW-F363). A base-row record carries no regime and keys on its cell, so a
 * regime capture can never mark its base row captured or current, nor the reverse.
 */
export function recordAnchorKey(modelId, tier, backend, regime = null, transformerVariant, decoder) {
  const pipeline = modelId === "ltx_2_5" ? ltx25CalibrationSuffix(backend, transformerVariant, decoder) : "";
  return `${modelId}:${tier}:${backend}${pipeline}${regime ? `:${regime}` : ""}`;
}

/** `--adapter` is a binary path, or a JSON array command (the way the harness fixtures are driven). */
export function providerCommand(adapter) {
  if (adapter.trimStart().startsWith("[")) {
    const command = JSON.parse(adapter);
    if (!Array.isArray(command) || command.length === 0 || command.some((part) => typeof part !== "string")) {
      fail("--adapter JSON form must be a non-empty array of strings");
    }
    return command;
  }
  return [path.resolve(adapter)];
}

export function anchorSlug(key) {
  return key.replaceAll(":", "-").replaceAll("_", "-");
}

/** The lanes `--probe-budget-minutes` can name, one entry per `PROBE_BUDGET_MINUTES` key. */
export const PROBE_BUDGET_LANES = Object.freeze(["video", "image"]);

/**
 * One `--probe-budget-minutes` value, merged onto whatever earlier occurrences of the flag set
 * (sc-22738 review). Returns `{ video, image }` with `null` for a lane the operator did not name,
 * which `probeBudgetMinutes` reads as "keep that lane's default".
 *
 * `240` sets both lanes; `video=240` or `video=240,image=90` sets only what it names. An unknown
 * lane is refused rather than ignored: a typo that silently left the budget at 165 is exactly the
 * failure the flag exists to rescue an operator from.
 */
export function parseProbeBudgetMinutes(raw, current = null) {
  const budget = { video: null, image: null, ...(current ?? {}) };
  const positive = (text, what) => {
    const minutes = Number(text);
    if (!Number.isFinite(minutes) || minutes <= 0) fail(`--probe-budget-minutes must be a positive number of minutes${what}`);
    return minutes;
  };
  const entries = String(raw).split(",").map((entry) => entry.trim()).filter(Boolean);
  if (entries.length === 0) fail("--probe-budget-minutes must be a positive number of minutes");
  for (const entry of entries) {
    // Split at the FIRST `=` and keep the whole remainder: `split("=", 2)` would drop everything
    // after the second one, so `video=240=99` would quietly book 240 — the silent acceptance this
    // flag exists to rule out. The remainder goes to `Number`, which refuses it.
    const equals = entry.indexOf("=");
    const [name, minutes] = equals === -1 ? [null, entry] : [entry.slice(0, equals), entry.slice(equals + 1)];
    if (name === null) {
      const both = positive(minutes, "");
      for (const lane of PROBE_BUDGET_LANES) budget[lane] = both;
      continue;
    }
    const lane = name.trim();
    if (!PROBE_BUDGET_LANES.includes(lane)) {
      fail(`--probe-budget-minutes names lane ${JSON.stringify(lane)}; the lanes are ${PROBE_BUDGET_LANES.join(", ")}`);
    }
    budget[lane] = positive(minutes, ` for ${lane}`);
  }
  return budget;
}

export function parseArgs(argv) {
  const args = {
    backend: null, adapter: null, inferenceRepo: null, workDir: null, campaign: null,
    anchors: null, models: [], skipCurrent: false, dryRun: false, commit: true, hfCache: [], list: false,
    probeBudgetMinutes: null, downloadMissing: false,
  };
  const value = (flag, index) => {
    const selected = argv[index + 1];
    if (selected === undefined || selected.startsWith("--")) fail(`${flag} requires one value`);
    return selected;
  };
  for (let index = 0; index < argv.length; index += 1) {
    const flag = argv[index];
    switch (flag) {
      case "--backend": args.backend = value(flag, index); index += 1; break;
      case "--adapter": args.adapter = value(flag, index); index += 1; break;
      case "--inference-repo": args.inferenceRepo = value(flag, index); index += 1; break;
      case "--work-dir": args.workDir = value(flag, index); index += 1; break;
      case "--campaign": args.campaign = value(flag, index); index += 1; break;
      case "--hf-cache": args.hfCache.push(value(flag, index)); index += 1; break;
      case "--anchors": args.anchors = value(flag, index).split(",").filter(Boolean); index += 1; break;
      case "--model": args.models.push(value(flag, index)); index += 1; break;
      case "--skip-current": args.skipCurrent = true; break;
      // Minutes, and fractional minutes are accepted: the budget is one number in one unit, and a
      // test (or a deliberately tight re-run) needs to express seconds without a second flag.
      // PER LANE too (sc-22738 review): `240` sets both lanes, `video=240,image=90` sets each on
      // its own, and the flag is repeatable — so the operator who has to give one wedged 14B video
      // cell more room can do it without also handing every image cell four hours to hang in.
      case "--probe-budget-minutes": {
        args.probeBudgetMinutes = parseProbeBudgetMinutes(value(flag, index), args.probeBudgetMinutes);
        index += 1;
        break;
      }
      // sc-22738. Off by default: a campaign that has its weights must never start a multi-GB
      // transfer, and the flag is the operator's statement that this box is allowed to fetch.
      case "--download-missing": args.downloadMissing = true; break;
      case "--dry-run": args.dryRun = true; break;
      case "--no-commit": args.commit = false; break;
      case "--list": args.list = true; break;
      default: fail(`unknown argument ${flag}`);
    }
  }
  if (!["mlx", "candle"].includes(args.backend)) fail("--backend must be mlx or candle");
  if (!args.list) {
    if (!args.workDir) fail("--work-dir is required (a directory OUTSIDE the checkout)");
    if (!args.inferenceRepo) fail("--inference-repo is required");
    if (!args.dryRun && !args.adapter) fail("--adapter is required for a real capture");
  }
  if (args.campaign && !/^[A-Za-z0-9._-]+$/.test(args.campaign)) {
    fail("--campaign must be one path segment, e.g. sc-12345");
  }
  return args;
}

export async function readPlan(root = ROOT) {
  const plan = JSON.parse(await readFile(path.join(root, PLAN_PATH), "utf8"));
  if (!plan.anchors || typeof plan.anchors !== "object") fail(`${PLAN_PATH} carries no anchors object`);
  return plan;
}

export async function readManifestModels(root = ROOT) {
  const body = await readFile(path.join(root, MANIFEST_PATH), "utf8");
  const manifest = JSON.parse(stripJsoncComments(body));
  const evidence = await readBuiltinMemoryEvidence(root);
  return projectBuiltinMemoryEvidence(manifest, evidence).models;
}

export async function readDeclaredLanes(root = ROOT) {
  const config = JSON.parse(await readFile(path.join(root, ANCHOR_LOADER_CONFIG_PATH), "utf8"));
  return new Set(Object.keys(config.models ?? {}));
}

/** `<backend>:<provider>` keys with a crate-closure declaration (runbook §7c). */
export async function readDeclaredProviders(root = ROOT) {
  const config = JSON.parse(await readFile(path.join(root, PROVIDER_CLOSURE_CONFIG_PATH), "utf8"));
  return new Set(Object.keys(config.providers ?? {}));
}

function captureMatchesPlannedRow(record, planned, backend, lowerBound = false) {
  if (!planned) return true;
  if (record.calibrationFingerprint !== planned.calibrationFingerprint || record.loadShape !== planned.loadShape) return false;
  const target = record.target ?? {};
  if (target.provider !== planned.provider || target.mode !== planned.mode || (target.overlay ?? "none") !== planned.overlay) return false;
  if (["width", "height", "frames", "batch"].some(axis => lowerBound
    ? (target.geometry?.[axis] ?? 1) > (planned.geometry?.[axis] ?? 1)
    : (target.geometry?.[axis] ?? 1) !== (planned.geometry?.[axis] ?? 1))) return false;
  if (planned.referenceCount !== undefined && (target.referenceCount ?? record.referenceCount ?? record.diagnostics?.referenceImages ?? record.diagnostics?.referenceCount ?? 0) !== planned.referenceCount) return false;
  if ((target.transformerVariant ?? null) !== (planned.transformerVariant ?? null) || (target.decoder ?? null) !== (planned.decoder ?? null)) return false;
  const expected = plannedAnchorStrategy(planned, backend);
  // A stopped capture has no provider strategy attestation. Its logical case ID
  // binds the requested strategy, parameters, fixture and target at the geometry
  // where it stopped. Compare that identity instead of requiring a completed record.
  if (lowerBound) {
    return record.logicalCaseId === logicalCaseId({
      harnessVersion: record.harnessVersion,
      evidenceScope: planned.evidenceScope,
      backend,
      loadShape: planned.loadShape,
      target,
      strategy: expected,
      sourceProvenance: planned.sourceProvenance,
      calibrationFingerprint: planned.calibrationFingerprint,
      fixture: planned.fixture,
      negative: false,
    });
  }
  const actual = record.strategy ?? {};
  const normalizedParameters = (parameters) => {
    const normalized = { ...(parameters ?? {}) };
    if (normalized.transformerWindowSize !== undefined) normalized.transformerWindowComponent ??= "dit";
    if (normalized.stageResidency === false) delete normalized.stageResidency;
    return normalized;
  };
  const actualParameters = normalizedParameters(actual.parameters);
  const expectedParameters = normalizedParameters(expected.parameters);
  return expected.rung === actual.rung && expected.engagedRungs.length === actual.engagedRungs?.length
    && expected.engagedRungs.every(rung => actual.engagedRungs.includes(rung))
    && Object.keys(expectedParameters).length === Object.keys(actualParameters).length
    && Object.entries(expectedParameters).every(([key, value]) => actualParameters[key] === value);
}

async function captureCurrencyContext(root) {
  const plan = await readPlan(root).catch(() => ({ anchors: {} }));
  const bundles = new Map();
  return {
    plan,
    async matches(anchor, key, lowerBound = false) {
      const planned = plan.anchors[key];
      if (!planned) return true;
      if (!lowerBound && key.endsWith(":optimized") && !["optimized", "resident_and_optimized"].includes(anchor.anchorRole)) return false;
      const source = anchor.source?.path;
      if (!source) return false;
      if (!bundles.has(source)) bundles.set(source, readFile(path.join(root, source), "utf8").then(JSON.parse).catch(() => null));
      const bundle = await bundles.get(source);
      const record = (lowerBound ? bundle?.exceededBounds : bundle?.records)?.find(record => record.id === anchor.source.recordId);
      return Boolean(record && captureMatchesPlannedRow(record, planned, anchor.backend, lowerBound));
    },
  };
}

export async function readMatrixCurrency(root = ROOT) {
  const current = new Map();
  let store;
  let closures;
  try {
    store = JSON.parse(await readFile(path.join(root, ANCHOR_STORE_PATH), "utf8"));
    closures = JSON.parse(await readFile(path.join(root, ANCHOR_LOADER_CONFIG_PATH), "utf8"));
  } catch {
    return current;
  }
  const context = await captureCurrencyContext(root);
  for (const anchor of store.anchors ?? []) {
    if (!anchor.modelId || !anchor.tier || !anchor.backend) continue;
    const declared = closures.models?.[`${anchor.modelId}:${anchor.backend}`]?.digest;
    const key = recordAnchorKey(anchor.modelId, anchor.tier, anchor.backend, null, anchor.transformerVariant, anchor.decoder);
    current.set(key, current.get(key) === true || (declared !== undefined && declared === anchor.source?.loaderClosureDigest && await context.matches(anchor, key)));
  }
  return current;
}

/**
 * Currency of the REGIME anchors (SW-F363), keyed like their plan rows
 * (`<modelId>:<tier>:<backend>:<regime>`). They are not matrix anchors — the matrix publishes the
 * cell's derivation anchor only — so `readMatrixCurrency` cannot see them; they live in the store's
 * `regimeAnchors`, and their currency is the same rule a measured lower bound's is
 * (`readExceededBounds`): the row's stamped `source.loaderClosureDigest` against the digest
 * `config/anchor-loader-closures.json` carries for its `(modelId, backend)` at the pin.
 */
export async function readRegimeAnchorCurrency(root = ROOT) {
  const current = new Map();
  let store;
  let closures;
  try {
    store = JSON.parse(await readFile(path.join(root, ANCHOR_STORE_PATH), "utf8"));
    closures = JSON.parse(await readFile(path.join(root, ANCHOR_LOADER_CONFIG_PATH), "utf8"));
  } catch {
    return current;
  }
  const context = await captureCurrencyContext(root);
  for (const anchor of store.regimeAnchors ?? []) {
    if (!anchor.modelId || !anchor.tier || !anchor.backend || !anchor.regime) continue;
    const declared = closures.models?.[`${anchor.modelId}:${anchor.backend}`]?.digest;
    const key = recordAnchorKey(anchor.modelId, anchor.tier, anchor.backend, anchor.regime, anchor.transformerVariant, anchor.decoder);
    current.set(key, current.get(key) === true || (declared !== undefined && declared === anchor.source?.loaderClosureDigest && await context.matches(anchor, key)));
  }
  return current;
}

/**
 * Qualified TASK-ROUTE captures (sc-25690), keyed like an anchor (`<modelId>:<tier>:<backend>`).
 *
 * A task route (`matrix.summary.taskRouteEntries` — the Iris-3B depth and restoration tasks) is a
 * planned, armed, captured cell that sits outside the matrix modalities, so the anchor store never
 * carries a row for it. Count authoritative complete records matching the exact planned endpoint
 * in the coverage inventory while keeping their currency and source record IDs separate.
 *
 * With no store row there is no stamped loader-closure digest to compare, so the rule is the
 * record's own: its `repositories.inference.closureDigest` — the provider crate closure the capture
 * ran under — against the digest `config/inference-provider-closures.json` carries for that
 * `(backend, provider)` at the pin. A qualified current record keeps the cell current; qualified
 * stale records remain historical measurements. Gated or mismatched records cannot satisfy an
 * endpoint. Reported only: nothing reads this at runtime.
 */
export async function readTaskRouteEvidence(root = ROOT) {
  const captures = new Map();
  let ids;
  let providers;
  let campaigns;
  try {
    const manifest = JSON.parse(
      stripJsoncComments(await readFile(path.join(root, MANIFEST_PATH), "utf8")),
    );
    providers = JSON.parse(await readFile(path.join(root, PROVIDER_CLOSURE_CONFIG_PATH), "utf8")).providers ?? {};
    const providerIds = new Set(
      Object.keys(providers)
        .map((key) => key.split(":")[1])
        .filter(Boolean),
    );
    ids = new Set(
      (manifest.models ?? [])
        .filter((model) => model.type === "utility" && providerIds.has(model.id))
        .map((model) => model.id),
    );
    campaigns = await readdir(path.join(root, "docs/calibration"), { withFileTypes: true });
  } catch {
    return captures;
  }
  if (ids.size === 0) return captures;
  const plan = await readPlan(root).catch(() => ({ anchors: {} }));
  for (const campaign of campaigns) {
    if (!campaign.isDirectory()) continue;
    let names;
    try {
      names = await readdir(path.join(root, "docs/calibration", campaign.name));
    } catch {
      continue;
    }
    for (const name of names) {
      if (!name.endsWith("-evidence.json")) continue;
      let bundle;
      try {
        bundle = JSON.parse(await readFile(path.join(root, "docs/calibration", campaign.name, name), "utf8"));
      } catch {
        continue;
      }
      for (const record of bundle.records ?? []) {
        const target = record.target ?? {};
        if (!ids.has(target.modelId) || !target.tier || !record.backend) continue;
        const declared = providers[`${record.backend}:${target.provider}`]?.digest;
        const measured = record.repositories?.inference?.closureDigest;
        const key = recordAnchorKey(target.modelId, target.tier, record.backend, target.anchorRegime, target.transformerVariant, target.decoder);
        const planned = plan.anchors[key];
        if (!planned) continue;
        const capture = captures.get(key) ?? { current: false, recordIds: [] };
        captures.set(key, capture);
        if (record.evidenceScope !== "authoritative" || !["complete", "runtime_complete"].includes(record.status)
          || record.measurementKind || !captureMatchesPlannedRow(record, planned, record.backend)) continue;
        try { validateRecord(record); } catch { continue; }
        if (!capture.recordIds.includes(record.id)) capture.recordIds.push(record.id);
        capture.current ||= typeof declared === "string" && declared === measured;
      }
    }
  }
  return captures;
}

export async function readTaskRouteCurrency(root = ROOT) {
  return new Map([...(await readTaskRouteEvidence(root))].map(([key, capture]) => [key, capture.current]));
}

/**
 * The measured lower bounds the store already holds, keyed like an anchor
 * (`<modelId>:<tier>:<backend>`), each with whether it is CURRENT (sc-22738).
 *
 * A bound is evidence about a cell exactly as a record is — the run established that this cell's
 * peak is at or above the footprint the guard stopped it at — but it is carried in the store's
 * `exceededBounds` array and its bundle's `records` array is empty, so neither `capturedInCampaign`
 * (which indexes `records`) nor the matrix's currency map (which publishes only anchors) could see
 * it. A cell the host has already proved it cannot finish therefore classified `runnable` and the
 * next `--skip-current` re-run would book the same 76-minute render again.
 *
 * Currency is the SAME rule a record's is (`generate-memory-matrix.mjs`, both `current:` sites):
 * the row's `source.loaderClosureDigest` against the digest `config/anchor-loader-closures.json`
 * carries for that `(modelId, backend)` at the pinned inference revision. So a bound stops
 * classifying its cell the moment a pin bump or a closure edit stales it — the same moment it stops
 * refusing anything in production — and the cell becomes capturable again with no edit here.
 */
export async function readExceededBounds(root = ROOT) {
  const bounds = new Map();
  let store;
  let closures;
  try {
    store = JSON.parse(await readFile(path.join(root, ANCHOR_STORE_PATH), "utf8"));
    closures = JSON.parse(await readFile(path.join(root, ANCHOR_LOADER_CONFIG_PATH), "utf8"));
  } catch {
    return bounds;
  }
  const context = await captureCurrencyContext(root);
  for (const bound of store.exceededBounds ?? []) {
    if (!bound.modelId || !bound.tier || !bound.backend) continue;
    const declared = closures.models?.[`${bound.modelId}:${bound.backend}`]?.digest;
    // SW-F363: a regime row's stop classifies that regime row, never its cell's base row.
    const key = recordAnchorKey(bound.modelId, bound.tier, bound.backend, bound.regime, bound.transformerVariant, bound.decoder);
    const current = declared !== undefined && declared === bound.source?.loaderClosureDigest && await context.matches(bound, key, true);
    // A cell can carry more than one bound (stops at more than one geometry, or a stale stop
    // beside the current one that superseded it at a wider geometry). The cell is `exceeded_current`
    // if ANY of them is current — the adapter's seam consults only the current bounds, so this
    // index must not let a stale row that happens to sort last overwrite a current one.
    const previous = bounds.get(key);
    if (previous?.current && !current) continue;
    bounds.set(key, {
      current,
      source: bound.source?.path ?? ANCHOR_STORE_PATH,
      observedFootprintBytes: bound.observedFootprintBytes ?? null,
    });
  }
  return bounds;
}

export async function compiledInferencePin(root = ROOT) {
  return inferenceRevision(root);
}

/** The manifest download that ships `tier` of `repo` for `modelId` — its revision names the snapshot. */
export function tierDownload(models, modelId, repo, tier) {
  const model = models.find((entry) => entry.id === modelId);
  if (!model) fail(`manifest has no model ${modelId}`);
  const downloads = (model.downloads ?? []).filter((download) => download.repo === repo);
  const primary = downloads.find((download) => download.variant === tier && !download.coRequisite);
  if (primary) return primary;
  const any = downloads.find((download) => /^[0-9a-f]{40}$/.test(download.revision ?? ""));
  if (!any) fail(`manifest ${modelId} has no download from ${repo}`);
  return any;
}

/**
 * The manifest download that ships EXACTLY `tier` of `repo` for `modelId`, or `undefined`.
 *
 * [`tierDownload`] deliberately falls back to any pinned download of the repository, because every
 * family before sc-22736 rehosted all three tiers under ONE revision and the fallback merely names
 * that revision. A per-(lane, tier) artifact cannot use it: the question there is whether this
 * repository ships this tier at all, and the fallback answers "yes" for every tier of every
 * repository that ships one.
 */
export function tierVariantDownload(models, modelId, repo, tier) {
  const model = models.find((entry) => entry.id === modelId);
  if (!model) fail(`manifest has no model ${modelId}`);
  return (model.downloads ?? []).find(
    (download) => download.repo === repo && download.variant === tier && !download.coRequisite,
  );
}

/**
 * The ARTIFACT one anchor binds, resolved per (lane, tier).
 *
 * Every family before sc-22736 rehosts all three tiers of both lanes in ONE repository under a
 * `<tier>/` subtree, so the family row's `env`/`repo` is the whole answer. The Wan 2.2 family is
 * not shaped that way, and the manifest is where that shows:
 *
 * * each model ships a `SceneWorks/…-mlx` rehost on `platforms: ["macos"]` and a separate
 *   `SceneWorks/…-candle` rehost on `["windows","linux"]`, so the two lanes load DIFFERENT
 *   repositories at different revisions, and
 * * the candle rehosts ship `q4` and `q8` only — the candle bf16 leg is the UPSTREAM
 *   `Wan-AI/Wan2.2-*-Diffusers` checkpoint, pinned separately, with weights at the snapshot root
 *   rather than under a `bf16/` subtree.
 *
 * A row therefore declares `artifacts[backend][tier]`, or `artifacts[backend]["*"]` for a whole
 * lane; anything an override omits falls back to the row itself. `layout: "flat"` marks the second
 * shape above — probing `<snapshot>/bf16` there would report `weights_missing` for a cell that is
 * staged, which is the wrong answer in the direction that hides work.
 */
/** The packed tiers a Candle-native twin may replace (SW-7285); bf16 keeps its family's source. */
export const PLATFORM_SPLIT_TIERS = Object.freeze(["q4", "q8"]);

/**
 * The Candle-native twin repository the manifest installs for `tier` of `modelId` on a Candle host,
 * or `undefined` (SW-7285). The same rule as the Rust `platform_tier_source`: a packed tier whose
 * primary row visible on windows/linux is PLATFORM-SCOPED (declares `platforms` that exclude some
 * OS), published (not `pendingArtifact`) and names a repository other than `baseRepo`. An untwinned
 * family — unscoped or every-OS rows, or rows from `baseRepo` itself — answers `undefined`, so its
 * artifact stays exactly the family row.
 */
export function candleTwinRepo(models, modelId, tier, baseRepo) {
  if (!PLATFORM_SPLIT_TIERS.includes(tier)) return undefined;
  const model = (models ?? []).find((entry) => entry.id === modelId);
  for (const os of ["windows", "linux"]) {
    const row = (model?.downloads ?? []).find(
      (download) => download.variant === tier && !download.coRequisite
        && (!Array.isArray(download.platforms) || download.platforms.includes(os)),
    );
    if (!row) continue;
    const platforms = row.platforms;
    const split = Array.isArray(platforms)
      && !["macos", "windows", "linux"].every((name) => platforms.includes(name));
    if (split && row.pendingArtifact !== true && row.repo && row.repo !== baseRepo) return row.repo;
    return undefined;
  }
  return undefined;
}

export function familyArtifact(family, backend, tier, { models, modelId } = {}) {
  // Two override shapes stack, narrowest last:
  //
  // * `lanes[backend]` (sc-22731) — a whole lane loads a different repository, and `tiered: false`
  //   there means the load root is the snapshot ITSELF, with no `<tier>` component.
  // * `artifacts[backend][tier]`, or `artifacts[backend]["*"]` (sc-22736) — one CELL loads a
  //   different repository, which is what the Wan 2.2 candle bf16 leg needs.
  // * `tiers[tier]` (sc-22732) — one TIER loads a different repository on BOTH lanes, which is what
  //   `ideogram_4`'s bf16 leg needs: it ships from `SceneWorks/ideogram-4` at its own revision while
  //   its q4/q8 siblings come from the packed `SceneWorks/ideogram-4-mlx` turnkey.
  //
  // Anything an override omits falls back to the family row.
  const lane = family.lanes?.[backend];
  const perTier = family.artifacts?.[backend];
  const override = perTier?.[tier] ?? perTier?.["*"];
  const merged = {
    env: family.env,
    repo: family.repo,
    // A family whose EVERY cell shares one root shape states it on the row itself (sc-25690: the
    // Iris task routes have a single tier, so there is no per-tier or per-lane override to hang
    // `layout`/`subdir` on). Absent on every older row, which keeps them byte-for-byte as before.
    ...(family.layout === undefined ? {} : { layout: family.layout }),
    ...(family.subdir === undefined ? {} : { subdir: family.subdir }),
    ...(lane ?? {}),
    ...(family.tiers?.[tier] ?? {}),
    ...(override ?? {}),
  };
  // `layout: "flat"` and `tiered: false` say the same thing; the first is this function's word for
  // it and the second is the family table's.
  // `subdir` (sc-25690) is the third shape: the load root is ONE named folder of the snapshot that
  // is not the tier — an Iris task export (`depth/`, `upscaler/`).
  const layout = merged.layout ?? (merged.subdir ? "subdir" : merged.tiered === false ? "flat" : "tiered");
  // SW-7285: a Candle cell of a packed tier the manifest platform-splits onto a Candle twin binds
  // the twin (same env, same tier layout) — unless the row already overrides that cell explicitly.
  if (backend === "candle" && models && modelId && override === undefined) {
    const twin = candleTwinRepo(models, modelId, tier, merged.repo);
    if (twin) return { ...merged, repo: twin, layout };
  }
  return { ...merged, layout };
}

/**
 * The path elements between a snapshot directory and the root an artifact loads from: none for a
 * `flat` artifact, the named folder for a `subdir` one (sc-25690), and the tier otherwise.
 */
export function artifactRootSuffix(artifact, tier) {
  if (artifact.layout === "flat") return [];
  if (artifact.layout === "subdir") {
    if (typeof artifact.subdir !== "string" || !/^[A-Za-z0-9_-]+$/.test(artifact.subdir)) {
      fail(`a subdir artifact of ${artifact.repo} must name exactly one path segment`);
    }
    return [artifact.subdir];
  }
  return [tier];
}

/** Snapshot revision directories of `repo` staged under one hub root. */
async function hostSnapshotRevisions(hub, repo) {
  try {
    return await readdir(path.join(hub, `models--${repo.replaceAll("/", "--")}`, "snapshots"));
  } catch {
    return [];
  }
}

/**
 * Where `tier` of `artifact` lives on this host, the revision that names it, and why it is absent.
 *
 * A download the manifest pins resolves the way every family always has. A download the manifest
 * ships WITHOUT a revision (the upstream Wan Diffusers checkpoints) has no revision to probe with,
 * so the revision is read off whatever snapshot of that repository is staged here. That is not a
 * weaker binding than the pinned case in the only place it matters — the adapter arm still
 * validates the repository it was handed and the resolved revision is written into the record —
 * but it IS host-dependent, so the reason string says so rather than reporting a missing pin as a
 * missing snapshot.
 */
export async function resolveArtifactRoot(models, modelId, tier, artifact, hubs) {
  const suffix = artifactRootSuffix(artifact, tier);
  const label = suffix.length > 0 ? `/${suffix.join("/")}` : "";
  const declared = tierVariantDownload(models, modelId, artifact.repo, tier);
  // sc-24112: a `pendingArtifact` row carries the null-SHA placeholder for an artifact that is not
  // on the Hub yet (its upload is the epic's terminal story), so there is no snapshot to probe and
  // none to fetch. `weights_missing` naming the pending row, never a probe of `@00000000`.
  if (declared?.pendingArtifact === true) {
    return {
      root: null,
      revision: null,
      expected: snapshotPath(hubs[0], artifact.repo, "<pending>", ...suffix),
      reason: `${artifact.repo}${label} is a pendingArtifact download (not yet published), so ${modelId}:${tier} has no root to bind`,
    };
  }
  const revision = tierDownloadRevision(models, modelId, artifact.repo, tier, declared);
  if (revision) {
    const root = await firstExistingDirectory(
      hubs.map((hub) => snapshotPath(hub, artifact.repo, revision, ...suffix)),
    );
    // sc-22738: present-but-empty is `weights_missing`, not a runnable root — see
    // `EMPTY_SNAPSHOT_PREFIX`.
    if (root && !(await directoryHasFiles(root))) {
      return { root: null, revision, expected: root, reason: `${EMPTY_SNAPSHOT_PREFIX}${root}` };
    }
    return {
      root,
      revision,
      ...(root ? { trustedRoot: path.resolve(root, ...Array(suffix.length + 2).fill("..")) } : {}),
      expected: snapshotPath(hubs[0], artifact.repo, revision, ...suffix),
      reason: `no ${artifact.repo}@${revision.slice(0, 8)}${label} on this host`,
    };
  }
  // An unpinned repository is probed by whatever revision is staged here, so an empty tree is
  // SKIPPED rather than reported: a second staged revision of the same repository may well hold the
  // weights. Only when no candidate holds a file does the empty one become the answer.
  let empty = null;
  for (const hub of hubs) {
    for (const candidate of await hostSnapshotRevisions(hub, artifact.repo)) {
      const root = snapshotPath(hub, artifact.repo, candidate, ...suffix);
      if (!(await firstExistingDirectory([root]))) continue;
      if (await directoryHasFiles(root)) return {
        root, revision: candidate, expected: root, reason: null,
        trustedRoot: path.resolve(root, ...Array(suffix.length + 2).fill("..")),
      };
      empty ??= root;
    }
  }
  if (empty) {
    return { root: null, revision: null, expected: empty, reason: `${EMPTY_SNAPSHOT_PREFIX}${empty}` };
  }
  return {
    root: null,
    revision: null,
    expected: snapshotPath(hubs[0], artifact.repo, "<revision>", ...suffix),
    reason:
      `${artifact.repo} is shipped without a pinned revision and no snapshot of it is staged on ` +
      `this host, so ${modelId}:${tier} has no root to bind`,
  };
}

/**
 * The revision of a pinned rehost that ships this tier under one revision for all of them.
 *
 * Only consulted when the manifest declares no download for exactly `(repo, tier)`: a rehost that
 * ships `q4`, `q8` and `bf16` under one revision is still resolvable through [`tierDownload`], and
 * a repository that ships NO tier of this model at all is a declaration error rather than a host
 * one, so it fails loudly here instead of reporting `weights_missing`.
 */
function tierDownloadRevision(models, modelId, repo, tier, declared) {
  if (declared) return declared.revision ?? null;
  return tierDownload(models, modelId, repo, tier).revision ?? null;
}

export const TOWER_HF_HUB = "/Volumes/Models/huggingface/hub"; // dev-host: allow-path models mount, E2

/** The hub when neither HF_HUB_CACHE nor HF_HOME is set: the Tower hub on a self-hosted Mac. */
export function defaultHubRoot(env = process.env, platform = process.platform) {
  if (env.DEV_HOST_ROOT && platform === "darwin") return TOWER_HF_HUB;
  return path.join(os.homedir(), ".cache", "huggingface", "hub"); // dev-host: allow-path huggingface_hub default when DEV_HOST_ROOT is unset
}

export function hubRoots(hfCache = [], env = process.env, platform = process.platform) {
  // Explicit --hf-cache roots first (repeatable), then the HF env convention. Never the SceneWorks
  // app's own data folder: measurement runs do not read or write user app data (E10).
  return [
    ...hfCache,
    env.HF_HUB_CACHE ?? (env.HF_HOME ? path.join(env.HF_HOME, "hub") : defaultHubRoot(env, platform)),
  ];
}

export function snapshotPath(hub, repo, revision, ...rest) {
  return path.join(hub, `models--${repo.replaceAll("/", "--")}`, "snapshots", revision, ...rest);
}

/** Whether `candidate` is a readable regular file (a symlink into the HF blob store counts). */
async function isFile(candidate) {
  try {
    return (await stat(candidate)).isFile();
  } catch {
    return false;
  }
}

async function firstExistingDirectory(candidates) {
  for (const candidate of candidates) {
    try {
      if ((await stat(candidate)).isDirectory()) return candidate;
    } catch { /* absent */ }
  }
  return null;
}

/**
 * sc-22738 (CUDA run 34272596969). The ONE spelling of "the directory is there and holds nothing".
 *
 * The Windows box's `E:\huggingface\hub` carried
 * `models--SceneWorks--Mage-Flow-Base\snapshots\d642341926…\q4` as an EMPTY directory — a hub fetch
 * that was interrupted after the snapshot tree was created and before a blob landed. Every probe in
 * this file asked only "is it a directory", so the cell planned `runnable`, the walk booked it, and
 * `hashArtifactInventory` then threw `artifact inventory is empty: …` out of `measureAnchor` and
 * killed the remaining 71 cells of a multi-hour walk.
 *
 * An empty (or otherwise unusable) staged root is a HOST CONDITION about one cell, exactly like an
 * absent one, so it classifies `weights_missing` with this prefix and — because the hub CLI resumes
 * an interrupted download — is eligible for `--download-missing` on the same pass.
 */
export const EMPTY_SNAPSHOT_PREFIX = "snapshot present but empty: ";

/**
 * Why `tierRoot` cannot be inventoried, as the per-cell `weights_missing` reason.
 *
 * `hashArtifactInventory`'s own "is empty" message is rewritten into this file's one spelling so an
 * operator reads the same phrase whether the classifier or the capture found the empty tree.
 */
export function inventoryUnusableReason(tierRoot, error) {
  const message = String(error?.message ?? error ?? "unknown failure");
  if (message.startsWith("artifact inventory is empty:")) return `${EMPTY_SNAPSHOT_PREFIX}${tierRoot}`;
  return `artifact inventory unusable at ${tierRoot}: ${message}`.slice(0, FAILURE_REASON_LIMIT);
}

/** Whether `directory` holds at least one file at any depth. A dangling symlink counts as a file
 *  here on purpose: it is a staging defect the inventory hash reports precisely, not an empty tree. */
export async function directoryHasFiles(directory) {
  let entries;
  try {
    entries = await readdir(directory, { withFileTypes: true });
  } catch {
    return false;
  }
  for (const entry of entries) {
    if (entry.isDirectory()) {
      if (await directoryHasFiles(path.join(directory, entry.name))) return true;
    } else {
      return true;
    }
  }
  return false;
}

/** A sharded safetensors component's index (`model.safetensors.index.json`, or Kolors' upstream
 *  `model.safetensors.index.fp16.json`): its `weight_map` names every shard the loader opens. */
export const SAFETENSORS_INDEX_PATTERN = /\.safetensors\.index(?:\.[^.]+)?\.json$/;

async function hasComponentWeights(root) {
  const entries = await readdir(root, { withFileTypes: true }).catch(() => []);
  for (const entry of entries) {
    if (!entry.name.endsWith(".safetensors")) continue;
    const info = await stat(path.join(root, entry.name)).catch(() => null);
    if (info?.isFile() && info.size > 0) return true;
  }
  return false;
}

// Validate a single `.safetensors` file by reading only its 8-byte length prefix and JSON tensor
// header (not the tensor payload). Returns `null` when the file is well-formed and its declared
// payload ends at the file's byte size, or a short reason describing the truncation/corruption.
export async function validateSafetensorsHeader(filePath) {
  let file;
  try {
    file = await open(filePath, "r");
    const size = (await file.stat()).size;
    const prefix = Buffer.alloc(8);
    if ((await file.read(prefix, 0, 8, 0)).bytesRead !== 8) return "missing header";
    const length = Number(prefix.readBigUInt64LE());
    if (!Number.isSafeInteger(length) || length < 2 || length > 16 * 1024 * 1024 || length + 8 > size) {
      return "invalid header length";
    }
    const bytes = Buffer.alloc(length);
    if ((await file.read(bytes, 0, length, 8)).bytesRead !== length) return "truncated header";
    const header = JSON.parse(bytes.toString("utf8"));
    if (!header || typeof header !== "object" || Array.isArray(header)) return "invalid header";
    const tensors = Object.entries(header).filter(([key]) => key !== "__metadata__");
    if (tensors.length === 0) return "no tensors";
    let end = 0;
    for (const [, tensor] of tensors) {
      const offsets = tensor?.data_offsets;
      if (!Array.isArray(offsets) || offsets.length !== 2 || !offsets.every(Number.isSafeInteger)
          || offsets[0] < 0 || offsets[1] < offsets[0]) return "invalid tensor offsets";
      end = Math.max(end, offsets[1]);
    }
    if (8 + length + end !== size) return `declares ${8 + length + end} bytes, found ${size}`;
    return null;
  } catch (error) {
    return error?.message ?? String(error);
  } finally {
    await file?.close();
  }
}

// SenseNova can have a config-only tier or a finalized but truncated blob. Read only
// the tensor header here: this is an inexpensive completeness check, not a content hash.
export async function incompleteTierWeights(root) {
  const entries = await readdir(root).catch(() => []);
  const weights = entries.filter((name) => name.endsWith(".safetensors"));
  if (weights.length === 0) return ["*.safetensors (no weights)"];
  const incomplete = [];
  for (const name of weights) {
    const reason = await validateSafetensorsHeader(path.join(root, name));
    if (reason) incomplete.push(`${name} (${reason})`);
  }
  return incomplete;
}

/**
 * Walk `root` (or only the explicit `files` list under `root` for shared-root families such as
 * `iris_3b`) and validate the header of every `.safetensors` file found.
 *
 * Returns `{ relative, absolute, reason }[]` sorted by `relative`. An empty tree or one with no
 * `.safetensors` files returns `[]` (presence is enforced by `requiredTierFiles` /
 * `incompleteTierWeights`). Dot-directories are skipped, matching `missingIndexedShards`.
 */
export async function corruptSafetensorsInTree(root, { files = null } = {}) {
  const corrupt = [];
  if (Array.isArray(files)) {
    for (const relative of [...files].sort((a, b) => a.localeCompare(b))) {
      if (!relative.endsWith(".safetensors")) continue;
      const absolute = path.join(root, relative);
      const reason = await validateSafetensorsHeader(absolute);
      if (reason) corrupt.push({ relative, absolute, reason });
    }
    return corrupt;
  }
  const visit = async (dir) => {
    let entries;
    try { entries = await readdir(dir, { withFileTypes: true }); } catch { return; }
    for (const entry of entries.sort((a, b) => a.name.localeCompare(b.name))) {
      if (entry.name.startsWith(".")) continue;
      const child = path.join(dir, entry.name);
      if (entry.isDirectory()) { await visit(child); continue; }
      if (!entry.name.endsWith(".safetensors")) continue;
      const reason = await validateSafetensorsHeader(child);
      if (reason) {
        corrupt.push({ relative: path.relative(root, child), absolute: child, reason });
      }
    }
  };
  await visit(root);
  return corrupt;
}

/**
 * The shards a tier root's own safetensors indexes name but the root does not hold, as paths
 * relative to `tierRoot` (sc-22738).
 *
 * A PRESENT tier root is not a complete one, and [`directoryHasFiles`] cannot tell them apart. CUDA
 * campaign run 34356681566 lost `qwen_image:bf16:candle` to `text encoder contract mismatch …
 * field architecture_header expected qwen2_5_vl_text` against a `bf16/text_encoder` whose pinned
 * revision is byte-identical to the q4/q8 one that the same contract accepted for
 * `qwen_image_edit_2511` on the same box — the only artifact that fails that signature is one with
 * no `model.layers.0.*` tensors, i.e. a partial shard set. Every sharded component ships the
 * inventory the engine will open, so an index naming an absent shard is `weights_missing` — named
 * shard by shard, like every other incomplete mirror this file classifies — and, because the hub CLI
 * resumes a partial download, `--download-missing` repairs it on the same pass instead of booking a
 * capture that dies inside the engine's contract. An unreadable index is reported the same way: a
 * truncated JSON is itself the incomplete mirror. Dot-directories are skipped as the engine's own
 * walkers skip them (`gen_core::weightsmeta::is_hidden_file`).
 */
export async function missingIndexedShards(tierRoot) {
  const missing = [];
  const visit = async (dir) => {
    let entries;
    try { entries = await readdir(dir, { withFileTypes: true }); } catch { return; }
    for (const entry of entries.sort((a, b) => a.name.localeCompare(b.name))) {
      if (entry.name.startsWith(".")) continue;
      const child = path.join(dir, entry.name);
      if (entry.isDirectory()) { await visit(child); continue; }
      if (!SAFETENSORS_INDEX_PATTERN.test(entry.name)) continue;
      const relativeIndex = path.relative(tierRoot, child);
      let weightMap;
      try {
        weightMap = JSON.parse(await readFile(child, "utf8")).weight_map;
      } catch (error) {
        missing.push(`${relativeIndex} (unreadable: ${String(error?.message ?? error)})`);
        continue;
      }
      if (!weightMap || typeof weightMap !== "object") {
        missing.push(`${relativeIndex} (no weight_map)`);
        continue;
      }
      for (const shard of [...new Set(Object.values(weightMap))].sort()) {
        if (typeof shard !== "string") continue;
        const candidate = path.join(dir, shard);
        try {
          if ((await stat(candidate)).isFile()) continue;
        } catch { /* absent or a dangling blob symlink: named below */ }
        missing.push(path.relative(tierRoot, candidate));
      }
    }
  };
  await visit(tierRoot);
  return missing;
}

/**
 * Decide what the run can do with one plan anchor: which adapter arm serves it, which weights
 * root it loads, and why it would be skipped. Pure apart from the directory probes.
 */
// Resolve only caller-provisioned local installs; never download or convert during a
// probe. Missing originals and missing derivations are host conditions, not missing arms.
async function classifyFlux3Anchor(row, parts, models, hubs, nativeRoots) {
  const { backend, tier } = parts;
  const base = parts.modelId === "flux3_klein_base";
  const repository = base ? FLUX3_BASE_REPOSITORY : FLUX3_REPOSITORY;
  const revision = base ? FLUX3_BASE_REVISION : FLUX3_REVISION;
  const conversion = flux3Conversion(backend, tier);
  if (!["bf16", "q4", "q8", ...(backend === "candle" ? ["fp8r", "nvfp4"] : [])].includes(tier)) {
    return { ...row, status: "harness_unsupported", reason: `FLUX3 ${backend} has no native ${tier} producer` };
  }
  const download = tierDownload(models, parts.modelId, repository, "bf16");
  if (download.revision !== revision) {
    return { ...row, status: "harness_unsupported", reason: "FLUX3 original revision differs from the pinned native provider" };
  }
  let nativeDownload;
  if (conversion) {
    const rows = models.find(model => model.id === parts.modelId)?.downloads ?? [];
    nativeDownload = rows.find(entry => entry.variant === tier
      && entry.repo === repository && entry.revision === revision
      && (!entry.platforms || entry.platforms.includes(backend === "mlx" ? "macos" : "windows") || (backend === "candle" && entry.platforms.includes("linux")))
      && entry.localDerivation?.conversion === conversion
      && Number.isSafeInteger(entry.localDerivation?.weightsBytes) && entry.localDerivation.weightsBytes > 0
      && /^[0-9a-f]{64}$/.test(entry.localDerivation?.weightsSha256 ?? ""));
    if (!nativeDownload) {
      row.roots.push({ label: "FLUX3 required pinned original (unverified/unavailable)", path: snapshotPath(hubs[0], repository, revision) });
      return { ...row, status: "weights_missing", reason: `${base ? "base " : ""}${backend}:${tier} requires verified conversion output size and SHA-256 pins; unrelated pins, self-reported receipts and dense fallback are invalid substitutes` };
    }
  }
  const expected = snapshotPath(hubs[0], repository, revision);
  const original = await firstExistingDirectory(hubs.map(hub => snapshotPath(hub, repository, revision)));
  row.roots.push({ label: "FLUX3 pinned original (external TE/AE)", path: original ?? expected });
  if (!original) return { ...row, status: "weights_missing", reason: `no ${repository}@${revision} original snapshot; provision the pinned original including text_encoder/ and ae.safetensors` };
  const originals = ["config.json", "ae.safetensors", "text_encoder/config.json", "text_encoder/tokenizer.json", "text_encoder/tokenizer_config.json"];
  const missing = [];
  for (const file of originals) if (!(await isFile(path.join(original, file)))) missing.push(file);
  if (!(await hasComponentWeights(path.join(original, "text_encoder")))) missing.push("text_encoder/*.safetensors");
  if (!(await isFile(path.join(original, "text_encoder/model.safetensors")))
    && !(await isFile(path.join(original, "text_encoder/model.safetensors.index.json")))) {
    missing.push("text_encoder/model.safetensors or model.safetensors.index.json");
  }
  missing.push(...await missingIndexedShards(path.join(original, "text_encoder")));
  if (missing.length) return { ...row, status: "weights_missing", reason: `FLUX3 original snapshot is missing external component files: ${missing.join(", ")}` };
  let root = original;
  if (conversion) {
    const data = process.env.SCENEWORKS_DATA_DIR;
    const derived = process.env.SCENEWORKS_FLUX3_KLEIN_DERIVED_ROOT
      ?? (data ? path.join(data, "models", "derived", parts.modelId) : null);
    const coordinate = `${parts.modelId}:${tier}:${backend}`;
    row.nativeProvision = { coordinate, source: original, action: "provision_flux3_native", tier, repository, revision, weightsBytes: nativeDownload.localDerivation.weightsBytes, weightsSha256: nativeDownload.localDerivation.weightsSha256 };
    root = nativeRoots?.get(coordinate) ?? (derived ? path.resolve(derived, tier, conversion) : null);
    if (!root) return { ...row, status: "weights_missing", reason: `FLUX3 ${backend}:${tier} requires a verified local ${conversion} package; native conversion is available from the pinned original` };
  } else if (tier !== "bf16") root = path.join(original, "variants", tier);
  row.roots.push({ label: `FLUX3 ${backend}:${tier} native package`, path: root });
  const required = ["config.json", "model.safetensors", ...(conversion ? ["flux3-conversion-receipt.json", "LICENSE.md", "NOTICE.md"] : tier === "bf16" ? [] : ["hf_quant_config.json", "manifest.json"])];
  const absent = [];
  for (const file of required) if (!(await isFile(path.join(root, file)))) absent.push(file);
  if (absent.length) return { ...row, status: "weights_missing", reason: `FLUX3 ${backend}:${tier} package ${root} is missing ${absent.join(", ")}; install/derive this exact native tier, never substitute dense weights` };
  // This binding is not an integrity attestation: the native loader full-hash verifies
  // the conversion receipt AND its external components before loading any tensors.
  delete row.nativeProvision;
  row.tierRoot = root;
  row.inventoryFiles = required;
  const trustedOriginal = path.dirname(path.dirname(original));
  row.inventoryTrustedRoot = conversion ? root : trustedOriginal;
  row.externalComponents = [
    { label: "text_encoder", root: path.join(original, "text_encoder"), trustedRoot: trustedOriginal },
    { label: "autoencoder", root: original, files: ["ae.safetensors"], trustedRoot: trustedOriginal },
  ];
  row.env.SCENEWORKS_FLUX3_KLEIN_REPOSITORY = repository;
  row.env.SCENEWORKS_FLUX3_KLEIN_REVISION = revision;
  row.env.SCENEWORKS_FLUX3_KLEIN_ROOT = root;
  row.env.SCENEWORKS_FLUX3_KLEIN_ORIGINAL_ROOT = original;
  row.env.SCENEWORKS_ADAPTER_REPOSITORY = repository;
  row.env.SCENEWORKS_ADAPTER_REVISION = revision;
  row.env.SCENEWORKS_ADAPTER_WEIGHTS_ROOT = root;
  row.env.SCENEWORKS_ADAPTER_COMPONENT_TEXT_ENCODER = path.join(original, "text_encoder");
  row.env.SCENEWORKS_ADAPTER_COMPONENT_AUTOENCODER = path.join(original, "ae.safetensors");
  row.artifact = { repository: repository, resolvedRevision: revision, variant: tier };
  return row;
}

const VACE_FUN_BASE_REPO = "SceneWorks/wan2.2-t2v-a14b-mlx";
const VACE_FUN_BASE_REVISION = "991eb255c544bbb2e1f1e07da4355c2f0a5337b7";
const VACE_FUN_BASE_FILES = ["t5_encoder.safetensors", "vae.safetensors", "tokenizer.json"];

const VACE_FUN_CANDLE_BASE_REPO = "Wan-AI/Wan2.1-T2V-14B-Diffusers";
const VACE_FUN_CANDLE_BASE_REVISION = "38ec498cb3208fb688890f8cc7e94ede2cbd7f68";
const VACE_FUN_TOKENIZER_REPO = "google/umt5-xxl";
const VACE_FUN_TOKENIZER_REVISION = "66cb9e7e85526fe440a945569e42c72fb6cbc0ad";

async function classifyVaceFunAnchor(row, models, hubs, nativeRoots) {
  const repo = "linoyts/Wan2.2-VACE-Fun-14B-diffusers";
  const revision = tierDownload(models, row.modelId, repo, row.tier).revision;
  const candle = row.backend === "candle";
  const baseRepo = candle ? VACE_FUN_CANDLE_BASE_REPO : VACE_FUN_BASE_REPO;
  const baseRevision = candle ? VACE_FUN_CANDLE_BASE_REVISION : VACE_FUN_BASE_REVISION;
  const baseSubdir = candle ? [] : ["q4"];
  const original = await firstExistingDirectory(hubs.map(hub => snapshotPath(hub, repo, revision)));
  const base = await firstExistingDirectory(hubs.map(hub => snapshotPath(hub, baseRepo, baseRevision, ...baseSubdir)));
  const tokenizer = candle ? await firstExistingDirectory(hubs.map(hub => snapshotPath(hub, VACE_FUN_TOKENIZER_REPO, VACE_FUN_TOKENIZER_REVISION))) : null;
  row.roots.push({ label: "VACE-Fun experts", path: original ?? snapshotPath(hubs[0], repo, revision) },
    { label: "Wan shared components", path: base ?? snapshotPath(hubs[0], baseRepo, baseRevision, ...baseSubdir) });
  if (candle) row.roots.push({ label: "UMT5 tokenizer", path: tokenizer ?? snapshotPath(hubs[0], VACE_FUN_TOKENIZER_REPO, VACE_FUN_TOKENIZER_REVISION) });
  if (!original || !base || (candle && !tokenizer)) return { ...row, status: "weights_missing", reason: "VACE-Fun requires the pinned experts and base-Wan shared components" };
  for (const dir of ["transformer", "transformer_2"]) {
    if (!(await isFile(path.join(original, dir, "config.json"))) || !(await hasComponentWeights(path.join(original, dir)))) return { ...row, status: "weights_missing", reason: `VACE-Fun source lacks ${dir} weights/config` };
  }
  if (candle) {
    for (const dir of ["text_encoder", "vae"]) {
      if (!(await isFile(path.join(base, dir, "config.json"))) || !(await hasComponentWeights(path.join(base, dir)))) return { ...row, status: "weights_missing", reason: `VACE-Fun shared base lacks ${dir} weights/config` };
    }
    if (!(await isFile(path.join(tokenizer, "tokenizer.json")))) return { ...row, status: "weights_missing", reason: "VACE-Fun lacks the exact UMT5 tokenizer" };
  } else {
    for (const file of VACE_FUN_BASE_FILES) if (!(await isFile(path.join(base, file)))) return { ...row, status: "weights_missing", reason: `VACE-Fun shared base lacks ${file}` };
  }
  const missing = [...await missingIndexedShards(original), ...(candle ? await missingIndexedShards(base) : [])];
  if (missing.length) return { ...row, status: "weights_missing", reason: `VACE-Fun missing shards ${missing.join(", ")}` };
  const coordinate = `wan_2_2_vace_fun_14b:assembled:${row.backend}`;
  const root = nativeRoots?.get(coordinate);
  if (!root) return { ...row, status: "weights_missing", reason: "VACE-Fun requires the load-ready linked expert/shared-component snapshot and source receipt", nativeProvision: { coordinate, action: "provision_vace_fun", tier: "assembled", source: original, base, ...(candle ? { tokenizer } : {}) } };
  row.tierRoot = root;
  row.env.SCENEWORKS_ADAPTER_WEIGHTS_ROOT = root;
  row.env.SCENEWORKS_ADAPTER_REPOSITORY = repo;
  row.env.SCENEWORKS_ADAPTER_REVISION = revision;
  row.artifact = { repository: repo, resolvedRevision: revision, variant: row.tier };
  row.vaceInventory = [
    { label: "experts", root: original, trustedRoot: path.dirname(path.dirname(original)) },
    ...(candle ? [
      ...["text_encoder", "vae"].map(label => ({ label, root: path.join(base, label), trustedRoot: path.dirname(path.dirname(base)) })),
      { label: "tokenizer", root: tokenizer, files: ["tokenizer.json"], trustedRoot: path.dirname(path.dirname(tokenizer)) },
    ] : [{ label: "shared-components", root: base, files: VACE_FUN_BASE_FILES, trustedRoot: path.dirname(path.dirname(path.dirname(base))) }]),
    { label: "source-receipt", root, files: ["wan-vace-fun-source-receipt.json"] },
  ];
  return row;
}

const IDEOGRAM46_NAMED_COMPONENTS = {
  fp8: "IDEOGRAM_4_6_FP8_SNAPSHOT",
  nf4: "IDEOGRAM_4_6_NF4_SNAPSHOT",
  "int8-convrot": "IDEOGRAM_4_6_CONVROT_SNAPSHOT",
};

// Resolve only actual shipped primary rows, with the original BF16 root supplying the stock
// tokenizer and shared components. A colocated component is not a second calibration cell.
function ideogram46Source(modelEntries, row) {
  const matchesPlatform = entry => !entry.platforms
    || entry.platforms.includes(row.backend === "mlx" ? "macos" : "windows")
    || (row.backend === "candle" && entry.platforms.includes("linux"));
  const entries = modelEntries.find(model => model.id === "ideogram_4_6_dev")?.downloads
    ?.filter(matchesPlatform) ?? [];
  const primary = entries.filter(entry => !entry.coRequisite);
  const exact = tier => {
    const candidates = primary.filter(entry => entry.variant === tier
      && typeof entry.repo === "string" && /^[0-9a-f]{40}$/.test(entry.revision ?? ""));
    return candidates.length === 1 ? candidates[0] : null;
  };
  const original = exact("bf16");
  const companion = entries.filter(entry => entry.coRequisite && entry.variant === row.tier
    && entry.repo === original?.repo && entry.revision === original?.revision);
  return {
    original: Object.hasOwn(IDEOGRAM46_NAMED_COMPONENTS, row.tier)
      ? (companion.length === 1 ? companion[0] : null)
      : original,
    selected: exact(row.tier),
  };
}

async function classifyIdeogram46Anchor(row, models, hubs, affineRoots) {
  const { original, selected } = ideogram46Source(models, row);
  if (!original || !selected || row.provider !== row.modelId) {
    return { ...row, status: "harness_unsupported", reason: "no exact primary Ideogram 4.6 tier for this backend" };
  }
  const snapshot = async (entry, label) => {
    const expected = snapshotPath(hubs[0], entry.repo, entry.revision);
    const root = await firstExistingDirectory(hubs.map(hub => snapshotPath(hub, entry.repo, entry.revision)));
    row.roots.push({ label, path: root ?? expected });
    if (!root || !Array.isArray(entry.files) || entry.files.length === 0) return null;
    for (const name of entry.files) {
      if (!(await isFile(path.join(root, name)))) return null;
    }
    return { label, root, files: entry.files, trustedRoot: path.dirname(path.dirname(root)) };
  };

  const base = await snapshot(original, "bf16-source");
  if (!base) return { ...row, status: "weights_missing", reason: "the pinned Ideogram 4.6 BF16 source files are incomplete" };
  row.env.SCENEWORKS_ADAPTER_WEIGHTS_ROOT = base.root;
  const component = Object.hasOwn(IDEOGRAM46_NAMED_COMPONENTS, row.tier)
    ? IDEOGRAM46_NAMED_COMPONENTS[row.tier] : null;
  const sources = [base];
  if (component) {
    if (row.backend !== "candle") {
      return { ...row, status: "harness_unsupported", reason: "Ideogram publisher weight dialects require Candle/CUDA" };
    }
    const native = await snapshot(selected, component);
    if (!native) return { ...row, status: "weights_missing", reason: `the pinned ${row.tier} publisher snapshot is incomplete` };
    row.env[`SCENEWORKS_ADAPTER_COMPONENT_${component}`] = native.root;
    sources.push(native);
  } else if (row.tier === "q4" || row.tier === "q8") {
    const derivation = selected.localDerivation;
    if (selected.repo !== original.repo || selected.revision !== original.revision
        || derivation?.fromVariant !== "bf16"
        || derivation?.conversion !== `ideogram-4-6-affine-cpu-g64-v1-${row.tier}`
        || derivation?.weightsFile !== "ideogram-affine-pack.json"
        || !Number.isSafeInteger(derivation?.weightsBytes) || derivation.weightsBytes < 1
        || !/^[0-9a-f]{64}$/.test(derivation?.weightsSha256 ?? "")) {
      return { ...row, status: "harness_unsupported", reason: "no pinned Ideogram affine derivation manifest" };
    }
    row.affineProvision = { source: base.root, tier: row.tier };
    const setting = `SCENEWORKS_IDEOGRAM46_${row.backend.toUpperCase()}_${row.tier.toUpperCase()}_ROOT`;
    const configured = affineRoots?.get(row.tier) ?? process.env[setting];
    const root = configured ? await firstExistingDirectory([configured]) : null;
    row.roots.push({ label: "native affine package", path: root ?? `(${setting} unset)` });
    if (!root) {
      return { ...row, status: "weights_missing", reason: `a live campaign derives the package from installed BF16, or set ${setting}` };
    }
    const manifest = path.join(root, derivation.weightsFile);
    const validManifest = await stat(manifest).then(async info => info.isFile()
      && info.size === derivation.weightsBytes
      && createHash("sha256").update(await readFile(manifest)).digest("hex") === derivation.weightsSha256
    ).catch(() => false);
    if (!validManifest) {
      return { ...row, status: "weights_missing", reason: "Ideogram affine manifest is missing or differs from its catalog pin" };
    }
    for (const name of ["text_encoder", "transformer"]) {
      const componentRoot = path.join(root, row.tier, name);
      if (!await firstExistingDirectory([componentRoot])) {
        return { ...row, status: "weights_missing", reason: `native affine package is missing ${row.tier}/${name}` };
      }
      row.env[`SCENEWORKS_ADAPTER_COMPONENT_${name.toUpperCase()}`] = componentRoot;
    }
    row.env.SCENEWORKS_ADAPTER_COMPONENT_IDEOGRAM_4_6_AFFINE_PACK = root;
    sources.push({ label: "native-affine", root });
  }
  row.env.SCENEWORKS_ADAPTER_REPOSITORY = selected.repo;
  row.env.SCENEWORKS_ADAPTER_REVISION = selected.revision;
  row.tierRoot = sources.at(-1).root;
  row.ideogram46Inventory = sources;
  row.artifact = { repository: selected.repo, resolvedRevision: selected.revision, variant: row.tier };
  return row;
}

// Existing families keep their byte-for-byte inventory semantics. FLUX3's split
// packages additionally bind the external components actually opened by the loader.
export async function hashAnchorInventory(row) {
  if (row.sideComponentInventory) {
    const { sideComponentInventory, ...baseRow } = row;
    const base = await hashAnchorInventory(baseRow);
    const hash = createHash("sha256").update("sceneworks-side-component-inventory-v1\0")
      .update(`${base.files}\0${base.bytes}\0${base.sha256}\n`);
    let { files, bytes } = base;
    for (const component of sideComponentInventory) {
      if (!component.files) {
        const inventory = await hashArtifactInventory(component.root);
        hash.update(`${component.label}\0${inventory.bytes}\0${inventory.sha256}\n`);
        files += inventory.files;
        bytes += inventory.bytes;
        continue;
      }
      for (const name of component.files) {
        const resolved = await realpath(path.join(component.root, name));
        const inventory = await hashArtifactInventory(path.dirname(resolved), { includeFiles: [path.basename(resolved)], includeEntries: true });
        // Bind the declared relative name and content, irrespective of whether
        // the cache uses a content-addressed symlink or a Windows file copy.
        hash.update(`${component.label}\0${name}\0${inventory.bytes}\0${inventory.entries[0].sha256}\n`);
        files += inventory.files;
        bytes += inventory.bytes;
      }
    }
    return { root: row.tierRoot, files, bytes, sha256: hash.digest("hex") };
  }
  if (row.ideogram46Inventory || row.vaceInventory) {
    const hash = createHash("sha256").update(row.vaceInventory ? "sceneworks-vace-fun-inventory-v1\0" : "sceneworks-ideogram46-inventory-v1\0");
    let bytes = 0;
    let files = 0;
    for (const source of row.ideogram46Inventory ?? row.vaceInventory) {
      const inventory = await hashArtifactInventory(source.root, {
        includeFiles: source.files, trustedRoot: source.trustedRoot,
      });
      hash.update(`${source.label}\0${inventory.bytes}\0${inventory.files}\0${inventory.sha256}\n`);
      bytes += inventory.bytes;
      files += inventory.files;
    }
    return { root: row.tierRoot, files, bytes, sha256: hash.digest("hex") };
  }
  const packageOptions = row.inventoryFiles
    ? { includeFiles: row.inventoryFiles, trustedRoot: row.inventoryTrustedRoot ?? row.tierRoot }
    : {};
  if (!row.externalComponents) return hashArtifactInventory(row.tierRoot, packageOptions);
  if (!["flux3_klein", "flux3_klein_base"].includes(row.modelId) || row.externalComponents.length !== 2
    || new Set(row.externalComponents.map(c => c.label)).size !== 2
    || row.externalComponents.some(c => !["text_encoder", "autoencoder"].includes(c.label))) {
    throw new Error("ambiguous FLUX3 external component inventory");
  }
  const original = row.env?.SCENEWORKS_FLUX3_KLEIN_ORIGINAL_ROOT;
  if (!original) throw new Error("FLUX3 external inventory has no pinned original root");
  for (const component of row.externalComponents) {
    const expected = component.label === "text_encoder" ? path.join(original, "text_encoder") : original;
    if (path.resolve(component.root) !== path.resolve(expected)
      || (component.label === "autoencoder" && JSON.stringify(component.files) !== '["ae.safetensors"]')
      || (component.label === "text_encoder" && component.files !== undefined)) {
      throw new Error(`ambiguous FLUX3 ${component.label} component path`);
    }
  }
  const components = [
    { label: "package", root: row.tierRoot, files: row.inventoryFiles, trustedRoot: packageOptions.trustedRoot },
    ...row.externalComponents,
  ].sort((a, b) => a.label.localeCompare(b.label));
  const hash = createHash("sha256").update("sceneworks-flux3-external-inventory-v1\0");
  const seen = new Map();
  let bytes = 0;
  let files = 0;
  for (const component of components) {
    const names = component.files ?? await listCachedArtifactFiles(component.root, component.trustedRoot);
    if (names.length === 0 || new Set(names).size !== names.length) throw new Error(`empty or ambiguous ${component.label} inventory`);
    for (const name of [...names].sort()) {
      const canonical = await realpath(path.join(component.root, name));
      // HashArtifactInventory enforces confinement, nonempty files and safe relative
      // names. Realpath deduplication avoids counting an overlapping blob twice.
      const inventory = await hashArtifactInventory(component.root, { includeFiles: [name], trustedRoot: component.trustedRoot });
      const previous = seen.get(canonical);
      if (previous && previous !== inventory.bytes) throw new Error("component file changed during inventory");
      if (!previous) { seen.set(canonical, inventory.bytes); bytes += inventory.bytes; files += 1; }
      hash.update(`${component.label}\0${name}\0${inventory.bytes}\0${inventory.sha256}\n`);
    }
  }
  return { root: row.tierRoot, files, bytes, sha256: hash.digest("hex") };
}

export async function classifyAnchor(key, planned, { models, backend, hubs, current, captured, bounds = new Map(), declaredLanes, declaredProviders, sdxlRoutes = null, wanMlxSealed = null, families = PROVIDER_FAMILIES, affineRoots, nativeRoots }) {
  const parts = anchorParts(key);
  const row = {
    key, ...parts, provider: planned.provider, status: "runnable", reason: null, env: {}, roots: [],
    ...(planned.transformerVariant ? { transformerVariant: planned.transformerVariant, decoder: planned.decoder } : {}),
    // SW-F363: what this row RENDERS beyond its cell — the overlay it loads, its load shape and the
    // one composition (rung, engaged set, exact parameters) `planAnchor` will send — so `--dry-run`
    // states it for every row and the overlay artifact below can be resolved from the row alone.
    overlay: planned.overlay, loadShape: planned.loadShape,
    strategy: plannedAnchorStrategy(planned, parts.backend),
    // sc-22738: an arm that emits a provider `sourceCapture` is the one that needs the raw-log pair
    // and the capture-dir environment. Defaulted here so no early-return row can reach
    // `measureAnchor` with the flag undefined; both terminal paths below set it from the family.
    sourceCapture: false, physical: false,
    // sc-22738: which wall-clock budget this probe carries (`PROBE_BUDGET_MINUTES`). The PLAN is
    // the authority and it already states it: a video anchor is one whose planned geometry renders
    // more than one frame. Derived rather than listed so a new video row cannot be given an image
    // lane's budget by omission — and set on the base row, so every early-return status carries it
    // too and `--dry-run` can print it for a cell it will not run.
    videoLane: Number(planned?.geometry?.frames ?? 1) > 1,
  };
  if (parts.backend !== backend) return { ...row, status: "other_backend", reason: `${parts.backend} lane` };
  const family = familyFor(parts.modelId, planned.provider, families);
  // No shipped family carries `harnessUnsupported` today (sc-22725 gave LTX-2.5's candle engine id
  // a real row). The status stays for the next provider whose adapter arm exists but whose
  // artifacts the harness cannot bind: it is the one refusal that is neither a missing arm nor a
  // missing declaration.
  //
  // KEPT DELIBERATELY (sc-22725 review): the `families` parameter above is a test seam and nothing
  // else — no caller passes it — and it exists so this otherwise-unreachable branch is driven by a
  // synthetic family rather than left uncovered. The alternative considered and rejected was
  // deleting the branch and the parameter together; that would make the next unbindable provider
  // report as `no_adapter_arm`, which is the wrong diagnosis and sends the reader to adapter work.
  if (family?.harnessUnsupported) return { ...row, status: "harness_unsupported", reason: family.harnessUnsupported };
  // sc-22729: the same refusal, scoped to ONE lane and DERIVED. A model whose engine cannot seal an
  // artifact identity for it on a lane is not a missing arm and not a missing declaration — the arm
  // exists and the plan declares the cell — so it reports the engine-side reason rather than
  // sending the reader to adapter work. With no inference checkout to read, there is no refusal at
  // all: the cell classifies normally and carries the note saying the comparison did not happen.
  if (family?.sdxlRoute && backend === "candle") {
    if (sdxlRoutes === null) {
      row.routeCheck = SDXL_ROUTES_UNCHECKED;
    } else {
      const drift = sdxlCandleRouteDrift(parts.modelId, parts.tier, sdxlRoutes, models);
      if (drift) return { ...row, status: "harness_unsupported", reason: drift };
    }
  }
  // sc-22738: the same shape again, on the MLX Wan lane. Declaration is not reach — the registry's
  // memory-strategy registration is shared by routes whose loaders do not all seal a receipt — so
  // the fact is read from the loader itself rather than from the declaration.
  if (family?.wanMlxSeal && backend === "mlx") {
    if (wanMlxSealed === null) {
      row.routeCheck = WAN_MLX_SEAL_UNCHECKED;
    } else {
      const gap = wanMlxSealGap(planned.provider, wanMlxSealed);
      if (gap) return { ...row, status: "harness_unsupported", reason: gap };
    }
  }
  if (!family || !family.arms.includes(backend)) {
    return {
      ...row, status: "no_adapter_arm",
      reason: `the ${backend} adapter implements no provider arm for ${planned.provider}`,
    };
  }
  if (captured.has(key)) return { ...row, status: "already_captured", reason: captured.get(key) };
  // sc-22738: a CURRENT measured lower bound is a captured cell, not an uncaptured one. The run that
  // produced it established the one fact a re-run could establish — this cell's peak is at or above
  // a footprint this host had to stop — so booking it again spends another guarded render (76
  // minutes for the bernini bf16 stop) to learn the same thing, and the only reason it stayed
  // `runnable` is that a bound's bundle carries no `records` entry for the classifier to see. A
  // STALE bound classifies nothing: the cell goes back to `runnable`, because the loader closure it
  // was measured under is no longer the one production loads.
  const bound = bounds.get(key);
  if (bound?.current) {
    return {
      ...row, status: "exceeded_current", current: true,
      reason:
        `exceeded bound recorded at the pinned inference revision (${bound.source}); the host `
        + "already proved this cell cannot complete under this loader closure",
    };
  }
  if (declaredLanes && !declaredLanes.has(`${parts.modelId}:${backend}`)) {
    return {
      ...row, status: "lane_undeclared",
      reason: `${parts.modelId}:${backend} has no loader-closure declaration in ${ANCHOR_LOADER_CONFIG_PATH}; --stamp-anchors would refuse it (runbook §7c)`,
    };
  }
  if (declaredProviders && !declaredProviders.has(`${backend}:${planned.provider}`)) {
    return {
      ...row, status: "provider_undeclared",
      reason: `${backend}:${planned.provider} has no crate-closure declaration in ${PROVIDER_CLOSURE_CONFIG_PATH}; the record would carry no closure digest (runbook §7c)`,
    };
  }
  if (current.get(key) === true) row.current = true;

  if (family.ideogram46) return classifyIdeogram46Anchor(row, models, hubs, affineRoots);
  if (family.flux3) return classifyFlux3Anchor(row, parts, models, hubs, nativeRoots);
  if (family.vaceFun) return classifyVaceFunAnchor(row, models, hubs, nativeRoots);

  if (family.ltx25) {
    // SW-7285: off-Mac the packed q4/q8 LTX-2.5 tiers install from the Candle-native GGML twin, while
    // the enhancer and the official dev refinement LoRA stay in the MLX bundle. Such a cell binds TWO
    // snapshots: the bundle (`--ltx25-snapshot-root`) and the twin's tier tree
    // (`--ltx25-tier-snapshot-root`), and its artifact identity is the twin's.
    const twin = backend === "candle" ? candleTwinRepo(models, parts.modelId, parts.tier, family.repo) : undefined;
    let tierArtifact = null;
    if (twin) {
      const twinDownload = tierVariantDownload(models, parts.modelId, twin, parts.tier);
      if (!twinDownload) return { ...row, status: "weights_missing", reason: `the manifest ships no ${twin} ${parts.tier} row` };
      const twinSnapshot = await firstExistingDirectory(hubs.map((hub) => snapshotPath(hub, twin, twinDownload.revision)));
      row.roots.push({ label: "ltx25 tier snapshot", path: twinSnapshot ?? snapshotPath(hubs[0], twin, twinDownload.revision) });
      if (!twinSnapshot) return { ...row, status: "weights_missing", reason: `no ${twin}@${twinDownload.revision.slice(0, 8)} snapshot on this host` };
      tierArtifact = { root: twinSnapshot, repository: twin, revision: twinDownload.revision };
    }
    const download = tierDownload(models, parts.modelId, family.repo, parts.tier);
    const snapshot = await firstExistingDirectory(hubs.map((hub) => snapshotPath(hub, family.repo, download.revision)));
    row.roots.push({ label: "ltx25 snapshot", path: snapshot ?? snapshotPath(hubs[0], family.repo, download.revision) });
    if (!snapshot) return { ...row, status: "weights_missing", reason: `no ${family.repo}@${download.revision.slice(0, 8)} snapshot on this host` };
    const missingSnapshot = [];
    for (const entry of family.requiredSnapshotEntries ?? []) {
      const candidate = path.join(snapshot, entry.path);
      const present = entry.dir
        ? (await firstExistingDirectory([candidate])) !== null
        : await isFile(candidate);
      if (!present) missingSnapshot.push(entry.path);
    }
    if (missingSnapshot.length > 0) {
      return {
        ...row, status: "weights_missing",
        reason: `${family.repo} snapshot ${snapshot} is missing ${missingSnapshot.join(", ")}, which the ${backend} arm opens beside the load root`,
      };
    }
    // Check the nested tier directory (`distilled/<tier>`) inside the resolved tier snapshot: a
    // snapshot that already carries `distilled/q4` exists on disk, so probing only the snapshot
    // root falsely marks `q8` or `bf16` runnable and prevents `--download-missing` from fetching
    // the missing tier.
    const tierBase = tierArtifact?.root ?? snapshot;
    const tierRepo = tierArtifact?.repository ?? family.repo;
    const transformerVariant = planned.transformerVariant ?? "distilled";
    const tierDir = path.join(tierBase, transformerVariant, parts.tier);
    if (!(await firstExistingDirectory([tierDir])) || !(await directoryHasFiles(tierDir))) {
      return {
        ...row, status: "weights_missing",
        reason: `${tierRepo} snapshot ${tierBase} is missing ${transformerVariant}/${parts.tier}, which the ${backend} arm opens as this tier's weights`,
      };
    }
    if (planned.decoder) {
      const decoderFile = planned.decoder === "diffvae" ? "vae_diffusion_decoder.safetensors" : "vae_decoder.safetensors";
      if (!(await isFile(path.join(tierDir, decoderFile)))) {
        return { ...row, status: "weights_missing", reason: `${tierDir} is missing ${decoderFile} for ${planned.decoder}` };
      }
    }
    const missingLtx25Shards = await missingIndexedShards(tierDir);
    if (missingLtx25Shards.length > 0) {
      return {
        ...row, status: "weights_missing",
        reason: `${tierRepo} snapshot ${tierBase} is missing ${missingLtx25Shards.join(", ")}, which its own safetensors shard index names beside it; the mirror is partial and --download-missing resumes it`,
      };
    }
    const corruptLtx25Weights = await corruptSafetensorsInTree(tierDir);
    if (corruptLtx25Weights.length > 0) {
      return {
        ...row, status: "weights_missing",
        corruptFiles: corruptLtx25Weights.map((entry) => entry.absolute),
        reason: `${tierRepo} snapshot ${tierBase} has corrupt safetensors weights in ${transformerVariant}/${parts.tier}: ${corruptLtx25Weights.map((entry) => `${entry.relative} (${entry.reason})`).join(", ")}; --download-missing unlinks and re-fetches corrupt blobs`,
      };
    }
    row.ltx25SnapshotRoot = snapshot;
    if (tierArtifact) row.ltx25TierSnapshotRoot = tierArtifact.root;
    row.sourceCapture = backend === "mlx" && family.sourceCapture === true;
    row.physical = backend === "mlx" && family.physical === true;
    // sc-22738: the weights identity a footprint hard stop would be bound against. It is the
    // runner's binding of what it set up for the capture, not a provider attestation — a killed
    // run attests nothing — so it names exactly the snapshot the row resolved above. LTX-2.5 rows
    // carry no inventory digest because the harness seals the snapshot itself.
    row.artifact = {
      repository: tierArtifact?.repository ?? family.repo,
      resolvedRevision: tierArtifact?.revision ?? download.revision,
      variant: parts.tier,
    };
    return row;
  }

  // The artifact is resolved per (lane, tier), not per family: SANA's two lanes load different
  // repositories (sc-22731) and a Wan 2.2 candle bf16 cell loads the upstream Diffusers checkpoint
  // rather than the packed rehost its q4/q8 siblings live in (sc-22736).
  const artifact = familyArtifact(family, backend, parts.tier, { models, modelId: parts.modelId });
  const resolved = await resolveArtifactRoot(models, parts.modelId, parts.tier, artifact, hubs);
  row.roots.push({
    label: artifact.layout === "flat" ? "snapshot root" : artifact.layout === "subdir" ? "task root" : "tier root",
    path: resolved.root ?? resolved.expected,
  });
  if (!resolved.root) {
    return { ...row, status: "weights_missing", reason: resolved.reason };
  }
  let tierRoot = resolved.root;
  if (family.anima) {
    const files = family.requiredTierFiles;
    for (const file of files) if (!(await isFile(path.join(tierRoot, file)))) {
      return { ...row, status: "weights_missing", reason: `Anima source is missing ${file}` };
    }
    if (backend === "mlx" && ["q4", "q8"].includes(parts.tier)) {
      const coordinate = `${parts.modelId}:${parts.tier}:${backend}`;
      const converted = nativeRoots?.get(coordinate);
      if (!converted) return { ...row, status: "weights_missing", reason: `Anima ${parts.tier} requires a native local quantized transformer`,
        nativeProvision: { coordinate, source: tierRoot, action: "provision_anima_native", tier: parts.tier } };
      tierRoot = converted;
    }
  }
  row.env[`SCENEWORKS_${artifact.env}_REPOSITORY`] = artifact.repo;
  row.env[`SCENEWORKS_${artifact.env}_REVISION`] = resolved.revision;
  row.env[`SCENEWORKS_${artifact.env}_ROOT`] = tierRoot;
  row.env.SCENEWORKS_ADAPTER_REPOSITORY = artifact.repo;
  row.env.SCENEWORKS_ADAPTER_REVISION = resolved.revision;
  row.env.SCENEWORKS_ADAPTER_WEIGHTS_ROOT = tierRoot;
  row.tierRoot = tierRoot;
  // sc-25690: a root that is SHARED with other artifacts (the Iris generation backbone lives at the
  // snapshot root beside the `depth/` and `upscaler/` task exports) inventories only its own
  // declared files — see the `iris_3b` family row.
  if (family.inventoryFiles) row.inventoryFiles = [...family.inventoryFiles];
  if (family.anima) row.inventoryFiles = [...family.requiredTierFiles];
  // The root from resolveArtifactRoot can be nested under snapshots/<revision>.
  // HF links may resolve anywhere inside THIS model repository's blob store;
  // private converted packages must remain confined to their own directory.
  if (row.inventoryFiles) row.inventoryTrustedRoot = tierRoot === resolved.root ? resolved.trustedRoot : tierRoot;
  // A converter-written file the ENGINE requires INSIDE the resolved tier root, beyond the weights
  // the manifest download ships (sc-22734 review). The SenseNova `_fast` rehosts are the live case:
  // `mlx-gen-sensenova`'s `production_calibration_identity` and `candle-gen-sensenova`'s
  // `fast_spec_is_the_premerged_turnkey` both WITHHOLD the production identity when a `_fast` tier
  // root carries no `distill_merged.json`, because without the marker the loader merges the distill
  // LoRA at load and the resident shape is not the one the anchor prices. Nine `_fast` MLX cells
  // would therefore hard-fail at capture with an identity mismatch, hours into a booked session,
  // over a fact this probe can read in a millisecond. Classified by name instead.
  // sc-22738 generalized the declaration from a flat list to a per-tier one: MiniMax-H3's text
  // encoder is packed inside the tier root at q4/q8 and taken from the dense upstream root at bf16,
  // so which file a root must carry depends on the tier being classified.
  const requiredTierFiles = requiredFilesFor(artifact.requiredTierFiles ?? family.requiredTierFiles, parts.tier);
  const missingTierFiles = [];
  for (const component of requiredFilesFor(artifact.requiredTensorComponents ?? family.requiredTensorComponents, parts.tier)) {
    if (!(await hasComponentWeights(path.join(resolved.root, component)))) {
      missingTierFiles.push(`${component}/*.safetensors`);
    }
  }
  for (const file of requiredTierFiles) {
    try {
      if (!(await stat(path.join(resolved.root, file))).isFile()) missingTierFiles.push(file);
    } catch { missingTierFiles.push(file); }
  }
  if (missingTierFiles.length > 0) {
    return {
      ...row, status: "weights_missing",
      reason: `tier root ${resolved.root} is missing ${missingTierFiles.join(", ")}, which the engine requires before it will publish this cell's calibration identity`,
    };
  }
  if (family.validateTierWeights) {
    const incomplete = await incompleteTierWeights(tierRoot);
    if (incomplete.length > 0) {
      const corrupt = await corruptSafetensorsInTree(tierRoot, { files: family.inventoryFiles });
      return {
        ...row, status: "weights_missing",
        ...(corrupt.length > 0 ? { corruptFiles: corrupt.map((entry) => entry.absolute) } : {}),
        reason: `tier root ${tierRoot} has incomplete weights: ${incomplete.join(", ")}; existing corrupt blobs require repair before capture`,
      };
    }
  }
  // sc-22738: a sharded component whose own index names a shard the root does not hold is a partial
  // mirror the engine's contract will refuse hours later (see `missingIndexedShards`).
  const missingShards = await missingIndexedShards(tierRoot);
  if (missingShards.length > 0) {
    return {
      ...row, status: "weights_missing",
      reason: `tier root ${tierRoot} is missing ${missingShards.join(", ")}, which its own safetensors shard index names beside it; the mirror is partial and --download-missing resumes it`,
    };
  }
  // A finalized-looking snapshot can still carry a truncated or corrupt `.safetensors` blob (e.g.
  // `realvisxl:bf16` text_encoder or `iris_3b:bf16` model.safetensors failing safetensors offset
  // validation at load). Validate every `.safetensors` header under the tier root so
  // `--download-missing` unlinks the corrupt blob and re-fetches it before booking a capture.
  const corruptTierWeights = await corruptSafetensorsInTree(tierRoot, { files: family.inventoryFiles });
  if (corruptTierWeights.length > 0) {
    return {
      ...row, status: "weights_missing",
      corruptFiles: corruptTierWeights.map((entry) => entry.absolute),
      reason: `tier root ${tierRoot} has corrupt safetensors weights: ${corruptTierWeights.map((entry) => `${entry.relative} (${entry.reason})`).join(", ")}; --download-missing unlinks and re-fetches corrupt blobs`,
    };
  }
  if (family.bundle) {
    // A pre-staged loose-file bundle rather than an HF snapshot, so it is probed through the
    // operator env the worker itself honours. Absent or incomplete is `weights_missing` — the same
    // class as a missing tier root, and NOT "runnable" (a cell whose identity stack cannot be bound
    // is not measurable on this host, and saying otherwise sends an operator to book a capture).
    // Absolute before it is probed or handed on: the adapter canonicalizes the value from the
    // HARNESS's cwd (lib.rs `pulid_identity_bundle`), so a relative export that resolved here
    // against node's cwd would be probed in one directory and opened in another.
    const bundleRoot = process.env[family.bundle.env] ? path.resolve(process.env[family.bundle.env]) : undefined;
    row.roots.push({ label: "pulid bundle", path: bundleRoot ?? `$${family.bundle.env}` });
    if (!bundleRoot) {
      return { ...row, status: "weights_missing", reason: `${family.bundle.env} is unset; the PuLID identity bundle is not staged on this host` };
    }
    const missing = [];
    for (const file of family.bundle.files) {
      try {
        if (!(await stat(path.join(bundleRoot, file))).isFile()) missing.push(file);
      } catch { missing.push(file); }
    }
    if (missing.length > 0) {
      return { ...row, status: "weights_missing", reason: `${family.bundle.env} bundle ${bundleRoot} is missing ${missing.join(", ")}` };
    }
    row.env[family.bundle.env] = bundleRoot;
    row.env.SCENEWORKS_ADAPTER_IDENTITY_ENCODER = path.join(bundleRoot, "pulid_flux_v0.9.1.safetensors");
    row.env.SCENEWORKS_ADAPTER_IDENTITY_EVA = path.join(bundleRoot, "eva02_clip_l_336.safetensors");
    row.env.SCENEWORKS_ADAPTER_IDENTITY_FACE_DIR = bundleRoot;
    row.sideComponentInventory = [{ label: "pulid identity", root: bundleRoot, files: family.bundle.files }];
  }
  // A directory of the artifact's OWN snapshot that the adapter binds through its own env var,
  // beside the tier root (sc-22737, LTX-2.3's dense Gemma text encoder). Unlike `upstream` it is
  // not a second repository and unlike `components` it is not a co-requisite download: it is a
  // SIBLING of `<snapshot>/<tier>`, shipped inside the same snapshot at the same revision, which
  // is exactly how candle.rs validates it (`validate_huggingface_snapshot_root(root, repo, rev,
  // "gemma", …)`). Absent is `weights_missing` for the same reason a missing tier root is: the
  // load cannot open, and calling the cell `runnable` would send an operator to book a capture
  // that fails on its text encoder.
  // SW-7285: when the tier root is a Candle-native twin (a different repository), the sibling is not
  // in the twin's snapshot — it stays in the family's own re-host (LTX-2.3's Gemma encoder in
  // `SceneWorks/ltx-2.3-mlx`) at that co-requisite row's pin, and the adapter is handed that
  // identity separately so it validates each root against the repository it actually came from.
  const siblingHome = artifact.repo === family.repo ? null : family.repo;
  for (const sibling of family.siblingRoots ?? []) {
    let base = path.dirname(resolved.root);
    let label = `${artifact.repo}@${resolved.revision.slice(0, 8)}/${parts.tier}`;
    if (siblingHome) {
      const home = tierDownloadRows(models, parts.modelId, siblingHome, parts.tier)
        .find((download) => /^[0-9a-f]{40}$/.test(download.revision ?? ""));
      if (!home) {
        return { ...row, status: "weights_missing", reason: `the manifest ships no pinned ${siblingHome} ${sibling.dir}/ for ${parts.modelId}` };
      }
      base = (await firstExistingDirectory(hubs.map((hub) => snapshotPath(hub, siblingHome, home.revision))))
        ?? snapshotPath(hubs[0], siblingHome, home.revision);
      label = `${siblingHome}@${home.revision.slice(0, 8)}`;
      row.env[`SCENEWORKS_${sibling.env}_REPOSITORY`] = siblingHome;
      row.env[`SCENEWORKS_${sibling.env}_REVISION`] = home.revision;
    }
    const siblingRoot = await firstExistingDirectory([path.join(base, sibling.dir)]);
    row.roots.push({
      label: `${sibling.dir} root`,
      path: siblingRoot ?? path.join(base, sibling.dir),
    });
    if (!siblingRoot) {
      return {
        ...row, status: "weights_missing",
        reason: `no ${sibling.dir}/ beside ${label} on this host`,
      };
    }
    const corruptSibling = await corruptSafetensorsInTree(siblingRoot);
    if (corruptSibling.length > 0) {
      return {
        ...row, status: "weights_missing",
        corruptFiles: corruptSibling.map((entry) => entry.absolute),
        reason: `${sibling.dir}/ root ${siblingRoot} has corrupt safetensors weights: ${corruptSibling.map((entry) => `${entry.relative} (${entry.reason})`).join(", ")}; --download-missing unlinks and re-fetches corrupt blobs`,
      };
    }
    row.env[`SCENEWORKS_${sibling.env}_ROOT`] = siblingRoot;
    if (sibling.env.endsWith("_TEXT_ENCODER")) {
      row.env.SCENEWORKS_ADAPTER_TEXT_ENCODER_ROOT = siblingRoot;
    } else {
      const siblingComponent = sibling.dir.toUpperCase().replace(/[^A-Z0-9]+/g, "_");
      if (siblingComponent) row.env[`SCENEWORKS_ADAPTER_COMPONENT_${siblingComponent}`] = siblingRoot;
    }
  }
  if (family.upstream) {
    const upstream = tierDownload(models, parts.modelId, family.upstream.repo, parts.tier);
    const upstreamRoot = await firstExistingDirectory(hubs.map((hub) => snapshotPath(hub, family.upstream.repo, upstream.revision)));
    row.roots.push({ label: "upstream root", path: upstreamRoot ?? snapshotPath(hubs[0], family.upstream.repo, upstream.revision) });
    if (!upstreamRoot) {
      return { ...row, status: "weights_missing", reason: `no ${family.upstream.repo}@${upstream.revision.slice(0, 8)} snapshot on this host` };
    }
    // sc-22738. A PRESENT snapshot is not a complete one. The dense MiniMax-H3 tree staged on the
    // capture host carried `vae/`, `audio_vae/`, `tokenizer/` and `FL2VA/` but no `text_encoder/`,
    // and because this branch only asked whether the snapshot directory existed, `--list` reported
    // `minimax_h3:bf16:mlx` runnable and the booked capture died on the missing directory instead.
    // The declared files are the ones the pinned loader opens under this root, so an incomplete
    // mirror is `weights_missing` — named file by file — exactly like an absent one.
    const missingUpstream = [];
    for (const file of requiredFilesFor(family.upstream.requiredFiles, parts.tier)) {
      try {
        if (!(await stat(path.join(upstreamRoot, file))).isFile()) missingUpstream.push(file);
      } catch { missingUpstream.push(file); }
    }
    for (const component of requiredFilesFor(family.upstream.requiredTensorComponents, parts.tier)) {
      const dir = path.join(upstreamRoot, component);
      if (!(await hasComponentWeights(dir))) missingUpstream.push(`${component}/*.safetensors`);
      else missingUpstream.push(...(await missingIndexedShards(dir)).map(file => path.join(component, file)));
    }
    if (missingUpstream.length > 0) {
      return {
        ...row, status: "weights_missing",
        reason: `${family.upstream.repo} snapshot ${upstreamRoot} is missing ${missingUpstream.join(", ")}, which the pinned loader opens under the snapshot root`,
      };
    }
    const corruptUpstream = await corruptSafetensorsInTree(upstreamRoot);
    if (corruptUpstream.length > 0) {
      return {
        ...row, status: "weights_missing",
        corruptFiles: corruptUpstream.map((entry) => entry.absolute),
        reason: `${family.upstream.repo} snapshot ${upstreamRoot} has corrupt safetensors weights: ${corruptUpstream.map((entry) => `${entry.relative} (${entry.reason})`).join(", ")}; --download-missing unlinks and re-fetches corrupt blobs`,
      };
    }
    row.env[`SCENEWORKS_${family.upstream.env}_REPOSITORY`] = family.upstream.repo;
    row.env[`SCENEWORKS_${family.upstream.env}_REVISION`] = upstream.revision;
    row.env[`SCENEWORKS_${family.upstream.env}_ROOT`] = upstreamRoot;
    // Families whose engines load from the upstream snapshot and stage tiered
    // components mirror the production worker's LoadSpec assembly.
    if (family.upstream.rootsLoad && row.tierRoot && path.resolve(row.tierRoot) !== path.resolve(upstreamRoot)) {
      row.env.SCENEWORKS_ADAPTER_WEIGHTS_ROOT = upstreamRoot;
      for (const name of [family.upstream.rootsLoad, ...requiredFilesFor(family.upstream.tierComponents, parts.tier)]) {
        row.env[`SCENEWORKS_ADAPTER_COMPONENT_${name.toUpperCase()}`] = path.join(row.tierRoot, name);
      }
      for (const name of requiredFilesFor(family.upstream.inventoryDirs, parts.tier)) {
        row.sideComponentInventory ??= [];
        row.sideComponentInventory.push({ label: `upstream ${name}`, root: path.join(upstreamRoot, name) });
      }
      if (family.upstream.inventoryFiles?.length) {
        row.sideComponentInventory ??= [];
        row.sideComponentInventory.push({ label: "upstream shared config", root: upstreamRoot, files: family.upstream.inventoryFiles });
      }
    }
  }
  // sc-22729: the caller-staged SDXL components. Their revisions come from the model's own
  // corequisite downloads, which are exactly the revisions `candle-gen-sdxl` validates against.
  // sc-22738: only on the lane whose engine opens them (`requiredComponentsFor`). An MLX SDXL cell
  // was reported `weights_missing` for a CLIP-bigG / fp16-fix-VAE snapshot that `mlx-gen-sdxl`
  // never reads — it declares `required_components: &[]` and loads both out of its own tier root.
  for (const component of requiredComponentsFor(family, backend, parts.tier)) {
    const download = tierDownload(models, parts.modelId, component.repo, parts.tier);
    // SW-7100: `subdir` binds ONE folder of the component snapshot (MiniMax-H3's `<tier>/text_encoder`)
    // rather than the snapshot itself, which is the directory the worker stages as the component.
    const subdir = component.subdirByTier?.[parts.tier] ?? component.subdir;
    const expected = snapshotPath(hubs[0], component.repo, download.revision, ...(subdir ? [subdir] : []));
    const root = await firstExistingDirectory(
      hubs.map((hub) => snapshotPath(hub, component.repo, download.revision, ...(subdir ? [subdir] : []))),
    );
    row.roots.push({ label: `component ${component.env}`, path: root ?? expected });
    if (!root) {
      return {
        ...row, status: "weights_missing",
        reason: `no ${component.repo}@${download.revision.slice(0, 8)}${subdir ? `/${subdir}` : ""} snapshot on this host`,
      };
    }
    // sc-25690: a component that declares the `files` its engine opens in it by name is checked for
    // them and for every shard its own index names — a config-only or half-fetched text encoder is
    // exactly as unloadable as an absent one (both Iris loaders price the tower from its shard
    // headers before reading a weight, so the load fails outright). A component declaring no
    // `files` (the SDXL three) keeps the directory-only probe it has always had.
    const bindSideComponent = ["instantid_realvisxl", "moss_image_base", "supra2_img"].includes(parts.modelId);
    const exactFiles = download.files?.every(file => !/[?*\[]/.test(file)) ? download.files : undefined;
    const requiredFiles = component.files ?? (bindSideComponent ? exactFiles : undefined);
    if (requiredFiles) {
      const missingComponentFiles = [];
      for (const file of requiredFiles) {
        if (!(await isFile(path.join(root, file)))) missingComponentFiles.push(file);
      }
      missingComponentFiles.push(...await missingIndexedShards(root));
      if (missingComponentFiles.length > 0) {
        return {
          ...row, status: "weights_missing",
          reason: `${component.repo} snapshot ${root} is missing ${missingComponentFiles.join(", ")}, which the ${backend} arm opens as this cell's staged component`,
        };
      }
    }
    const corruptComponent = await corruptSafetensorsInTree(root);
    if (corruptComponent.length > 0) {
      return {
        ...row, status: "weights_missing",
        corruptFiles: corruptComponent.map((entry) => entry.absolute),
        reason: `${component.repo} snapshot ${root} has corrupt safetensors weights: ${corruptComponent.map((entry) => `${entry.relative} (${entry.reason})`).join(", ")}; --download-missing unlinks and re-fetches corrupt blobs`,
      };
    }
    row.env[component.env] = root;
    const componentMatch = /_COMPONENT_([A-Z0-9_]+)$/.exec(component.env);
    if (componentMatch) row.env[`SCENEWORKS_ADAPTER_COMPONENT_${componentMatch[1]}`] = root;
    if (bindSideComponent) {
      row.sideComponentInventory ??= [];
      row.sideComponentInventory.push({ label: component.env, root, files: requiredFiles });
    }
  }
  if (parts.modelId === "supra2_img") {
    const coordinate = `${parts.modelId}:${parts.tier}:${backend}`;
    const converted = nativeRoots?.get(coordinate);
    if (!converted) {
      return { ...row, status: "weights_missing", reason: "Supra2 requires the verified native converted bundle",
        nativeProvision: { coordinate, source: tierRoot, action: "provision_supra2_native", tier: parts.tier,
          textEncoder: row.env.SCENEWORKS_ADAPTER_COMPONENT_TEXT_ENCODER,
          vae: row.env.SCENEWORKS_ADAPTER_COMPONENT_VAE } };
    }
    const convertedFiles = ["supra2_bundle.json", "denoiser.safetensors", "conditioning.safetensors"];
    for (const file of convertedFiles) {
      if (!(await isFile(path.join(converted, file)))) {
        return { ...row, status: "weights_missing", reason: `Supra2 converted bundle is missing ${file}` };
      }
    }
    row.sideComponentInventory.push({ label: "Supra2 pinned checkpoint", root: tierRoot, files: SUPRA2_SOURCE_FILES });
    row.roots.push({ label: "converted native bundle", path: converted });
    row.tierRoot = converted;
    row.inventoryTrustedRoot = converted;
    row.inventoryFiles = convertedFiles;
    row.env.SCENEWORKS_SUPRA2_IMG_ROOT = converted;
    row.env.SCENEWORKS_ADAPTER_WEIGHTS_ROOT = converted;
  }
  // An identity stack the worker fetches on first use rather than declaring as a manifest download
  // has nothing for the harness to resolve, so the operator stages it and names it here. An unset
  // or absent path is `weights_missing` — the host simply lacks the artifact — not a gap.
  for (const staging of family.stagedEnv ?? []) {
    const name = staging.env;
    const staged = process.env[name];
    const root = staged ? await firstExistingDirectory([staged]) : null;
    row.roots.push({ label: `staged ${name}`, path: staged ?? `(${name} unset)` });
    if (!root) {
      return { ...row, status: "weights_missing", reason: `${name} is unset or names no directory on this host` };
    }
    const missingStaged = [];
    for (const file of staging.files ?? []) {
      if (!(await isFile(path.join(root, file)))) missingStaged.push(file);
    }
    if (missingStaged.length > 0) {
      return {
        ...row, status: "weights_missing",
        reason: `${name} directory ${root} is missing ${missingStaged.join(", ")}, which the adapter arm opens under it`,
      };
    }
    row.env[name] = root;
    row.sideComponentInventory ??= [];
    row.sideComponentInventory.push({ label: name, root, files: staging.files });
    if (name === "SCENEWORKS_INSTANTID_WEIGHTS") {
      row.env.SCENEWORKS_ADAPTER_IP_ADAPTER_PATH = path.join(root, "ip-adapter.safetensors");
      row.env.SCENEWORKS_ADAPTER_IDENTITY_FACE_DIR = root;
    } else if (name === "SCENEWORKS_INSTANTID_CONTROLNET") {
      row.env.SCENEWORKS_ADAPTER_CONTROL_PATH = root;
    }
  }
  if (family.bundle || family.stagedEnv?.length) {
    row.sideComponentInventory.push({
      label: "identity reference fixture",
      root: path.join(ROOT, "tests", "fixtures", "describer-compare"),
      files: ["pulid-flux-portrait.png"],
    });
  }
  // A member-specific artifact the manifest does not ship (the Qwen edit Lightning distill LoRA), or
  // the overlay artifact this row's declared overlay installs (SW-F363): its repository and revision
  // are pinned in the family row, so the root is the snapshot itself.
  const side = sideArtifactFor(family, row);
  if (side) {
    const sideRoot = await firstExistingDirectory(hubs.map((hub) => snapshotPath(hub, side.repo, side.revision)));
    row.roots.push({ label: "side artifact", path: sideRoot ?? snapshotPath(hubs[0], side.repo, side.revision) });
    if (!sideRoot) {
      return { ...row, status: "weights_missing", reason: `no ${side.repo}@${side.revision.slice(0, 8)} snapshot on this host` };
    }
    // sc-22738. A PRESENT snapshot is not the pinned FILE. The Lightning snapshot staged on this
    // capture host holds the 8-step distill and NOT the pinned 4-step one the arm joins
    // (mlx.rs / candle.rs `qwen_edit_lightning_adapter`, `protocol::QWEN_EDIT_LIGHTNING_FILE`), so
    // asking only whether the snapshot directory existed reported all three
    // `qwen_image_edit_2511_lightning` cells runnable and every booked capture died on
    // `the Lightning distill LoRA is not at …`. The declared file IS the one the arm opens, so an
    // incomplete mirror is `weights_missing` — named — exactly like an absent one.
    if (side.file && !(await isFile(path.join(sideRoot, side.file)))) {
      return {
        ...row, status: "weights_missing",
        reason: `${side.repo} snapshot ${sideRoot} is missing ${side.file}, which the adapter arm attaches as this row's LoRA`,
      };
    }
    row.env[`SCENEWORKS_${side.env}_REPOSITORY`] = side.repo;
    row.env[`SCENEWORKS_${side.env}_REVISION`] = side.revision;
    row.env[`SCENEWORKS_${side.env}_ROOT`] = sideRoot;
    const adapterPath = side.file ? path.join(sideRoot, side.file) : sideRoot;
    row.env.SCENEWORKS_ADAPTER_ADAPTERS_JSON = JSON.stringify([
      {
        path: adapterPath,
        scale: side.scale ?? 1.0,
        kind: side.kind ?? "lora",
        role: side.role ?? "lora",
        name: side.env,
        repository: side.repo,
        revision: side.revision,
      },
    ]);
  }
  row.sourceCapture = backend === "mlx" && family.sourceCapture === true;
  row.physical = backend === "mlx" && family.physical === true;
  // sc-22738: see the LTX-2.5 branch — the tier root this row resolved, named so a hard stop can
  // state WHICH weights reached the footprint it bounds. `measureAnchor` fills the inventory digest
  // in from the same hash it exports to the adapter.
  row.artifact = {
    repository: artifact.repo,
    resolvedRevision: resolved.revision,
    variant: parts.tier,
  };
  return row;
}

// ---------------------------------------------------------------------------------------------
// `--download-missing`: fetch the pinned snapshots a `weights_missing` anchor needs (sc-22738)
// ---------------------------------------------------------------------------------------------
//
// The campaign runs on boxes that do not hold the whole catalog: the Windows CUDA runner's
// `E:\huggingface\hub` carries a fraction of what the plan declares, and every anchor whose pinned
// snapshot is under none of the `--hf-cache` roots classifies `weights_missing` and is skipped.
// Copying the missing snapshots off the Mac's SSD is slower than fetching them from the hub on that
// box's own link (2026-09-08), so the walk can fetch them itself.
//
// Everything below is DERIVED from what the plan already knows — the family row that says which
// repositories one anchor binds, and the manifest download rows that pin each repository's revision
// and its file globs. Nothing here decides what an anchor needs; `classifyAnchor` does, and it
// decides again after the fetch. The flag is opt-in and touches ONLY rows the plan classified
// `weights_missing`: a runnable anchor is never re-fetched, and no other status is reconsidered.

/** The Hugging Face CLI, newest spelling first. `hf` superseded `huggingface-cli`; both take the
 *  same `download <repo> --revision … --include … --cache-dir …` form the runbook documents. */
export const HF_CLI_CANDIDATES = Object.freeze(["hf", "huggingface-cli"]);

/**
 * Which of [`HF_CLI_CANDIDATES`] this host can run, or `null` when it can run none (sc-22738).
 *
 * WHY IT IS PROBED ONCE, UP FRONT. Without this, a box with no Hugging Face CLI answered
 * `--download-missing` with N identical per-cell `download failed: … ENOENT` lines buried in a
 * multi-hour walk log, and the operator's only summary was a wall of `weights_missing` rows that
 * look exactly like the ones a box legitimately does not hold. The condition is not per-cell — it
 * is one fact about the runner — so it is stated once, loudly, and then quoted on every cell it
 * silences.
 *
 * A CLI that exists but exits non-zero on `--version` still counts as present: that is a broken
 * install, and the real download's own error is a better description of it than anything guessed
 * here. Only ENOENT — nothing of that name on PATH — moves on to the next spelling.
 */
export async function firstAvailableHfCli({ clis = HF_CLI_CANDIDATES, runCommand = run, env = process.env } = {}) {
  for (const cli of clis) {
    try {
      await runCommand(cli, ["--version"], { env });
      return cli;
    } catch (error) {
      if (error?.code !== "ENOENT") return cli;
    }
  }
  return null;
}

/** The one reason a cell carries when the runner cannot fetch at all. */
export const DOWNLOAD_UNAVAILABLE_REASON =
  `no Hugging Face CLI on PATH (tried ${HF_CLI_CANDIDATES.join(", ")}), so --download-missing `
  + "fetched nothing on this runner";

/** This host in the manifest's own platform vocabulary. */
export function manifestPlatform(platform = process.platform) {
  if (platform === "darwin") return "macos";
  if (platform === "win32") return "windows";
  return "linux";
}

/**
 * The manifest download rows that ship `tier` of `repo` for `modelId` — the tier's own rows plus
 * every tier-independent co-requisite of the same repository.
 *
 * Narrowed to THIS host's platform, because several families ship a different file set per platform
 * (MiniMax-H3's dense upstream ships `transformer/*` on windows/linux and only the text encoder on
 * macOS) and fetching the union would pull tens of GB no lane loads. The narrowing is fail-safe: a
 * repository whose rows are all scoped to other platforms falls back to the unfiltered set rather
 * than resolving to "no globs", which downstream would read as "fetch the whole repository".
 */
export function tierDownloadRows(models, modelId, repo, tier, platform = manifestPlatform()) {
  const model = models.find((entry) => entry.id === modelId);
  if (!model) return [];
  const rows = (model.downloads ?? []).filter(
    (download) => download.repo === repo && (download.variant === undefined || download.variant === tier),
  );
  const scoped = rows.filter((download) => !download.platforms || download.platforms.includes(platform));
  return scoped.length > 0 ? scoped : rows;
}

/**
 * Every pinned snapshot ONE anchor binds, as `{ label, repo, revision, include, estimatedBytes }`,
 * plus the roots that cannot be fetched at all and why.
 *
 * The repositories are exactly the ones `classifyAnchor` probes for this cell — the LTX-2.5
 * snapshot the harness binds through `--ltx25-snapshot-root`, or else the per-(lane, tier) artifact
 * `familyArtifact` resolves; the `upstream` root; the caller-staged `components` in both their array
 * (SDXL — lane-filtered by `requiredComponentsFor`, so a lane whose engine never opens a co-requisite
 * is never asked to fetch it) and object (Mage-Flow) shapes; and the member's `sideArtifact`.
 * `siblingRoots` need no entry while a sibling lives INSIDE the artifact's own snapshot at the same
 * revision, so the tier root's co-requisite rows already carry its globs; a Candle-twin tier root
 * (SW-7285) adds the family's own re-host for the sibling's co-requisite rows.
 *
 * Two things are deliberately NOT fetchable, and are reported rather than guessed at:
 *
 *   - a repository the manifest ships with NO pinned revision. `--revision` is ALWAYS the pinned
 *     revision here; falling back to `main` would fetch whatever the branch points at today,
 *     which is not the artifact the anchor prices;
 *   - a `bundle` / `stagedEnv` root (PuLID's identity bundle, the InstantID stack), which is a
 *     pre-staged directory named by an operator env var and not a hub repository at all.
 */
export function anchorDownloadTargets(row, models, { families = PROVIDER_FAMILIES, platform = manifestPlatform() } = {}) {
  const targets = [];
  const unfetchable = [];
  const family = familyFor(row.modelId, row.provider, families);
  if (!family) return { targets, unfetchable: [`no artifact family declares ${row.modelId} on provider ${row.provider}`] };

  const repositories = [];
  if (family.vaceFun) {
    const download = tierDownload(models, row.modelId, family.repo, row.tier);
    targets.push({ label: "experts", repo: family.repo, revision: download.revision, include: ["transformer/*", "transformer_2/*"], estimatedBytes: download.estimatedSizeBytes });
    if (row.backend === "candle") {
      targets.push({ label: "shared base", repo: VACE_FUN_CANDLE_BASE_REPO, revision: VACE_FUN_CANDLE_BASE_REVISION, include: ["text_encoder/*", "vae/*"] });
      targets.push({ label: "tokenizer", repo: VACE_FUN_TOKENIZER_REPO, revision: VACE_FUN_TOKENIZER_REVISION, include: ["tokenizer.json"] });
    } else {
      targets.push({ label: "shared base", repo: VACE_FUN_BASE_REPO, revision: VACE_FUN_BASE_REVISION, include: VACE_FUN_BASE_FILES.map(file => `q4/${file}`) });
    }
    return { targets, unfetchable };
  }
  if (family.ideogram46) {
    const { original, selected } = ideogram46Source(models, row);
    if (!original || !selected) {
      return { targets, unfetchable: ["no exact primary Ideogram 4.6 tier for this backend"] };
    }
    // The native affine package is derived separately from its pinned HF origin.
    const entries = selected.repo === original.repo && selected.revision === original.revision
      ? [original] : [original, selected];
    for (const entry of entries) {
      targets.push({ label: entry.variant, repo: entry.repo, revision: entry.revision,
        include: entry.files, estimatedBytes: entry.estimatedSizeBytes });
    }
    return { targets, unfetchable };
  }
  if (family.ltx25) {
    repositories.push({ label: "ltx25 snapshot", repo: family.repo });
    // SW-7285: a Candle q4/q8 cell's tier tree lives in the twin (see `classifyAnchor`).
    const twin = row.backend === "candle" ? candleTwinRepo(models, row.modelId, row.tier, family.repo) : undefined;
    if (twin) repositories.push({ label: "ltx25 tier snapshot", repo: twin });
  }
  else {
    const artifact = familyArtifact(family, row.backend, row.tier, { models, modelId: row.modelId });
    repositories.push({
      label: "tier root",
      repo: artifact.repo,
      includeDotfiles: artifact.includeDotfiles === true,
    });
    // SW-7285: a twin tier root does not carry the family's sibling (LTX-2.3's `gemma/`); fetch it
    // from the family's own re-host, which is where `classifyAnchor` probes it.
    if ((family.siblingRoots ?? []).length > 0 && artifact.repo !== family.repo) {
      repositories.push({ label: "sibling root", repo: family.repo });
    }
  }
  if (family.upstream) repositories.push({ label: "upstream root", repo: family.upstream.repo });
  for (const component of requiredComponentsFor(family, row.backend, row.tier)) {
    repositories.push({ label: `component ${component.env}`, repo: component.repo });
  }

  const seen = new Set();
  for (const { label, repo, includeDotfiles = false } of repositories) {
    const rows = tierDownloadRows(models, row.modelId, repo, row.tier, platform);
    if (rows.length === 0) {
      unfetchable.push(`the manifest declares no ${repo} download for ${row.modelId}:${row.tier}`);
      continue;
    }
    // One target per (repo, revision): a family whose co-requisites sit at a different revision
    // from its tier weights is two fetches, never one fetch at whichever revision sorted first.
    // sc-24112: a `pendingArtifact` row's null-SHA placeholder names no Hub commit, so it is
    // unfetchable — never a `--revision 0000…` download.
    if (rows.every((download) => download.pendingArtifact === true)) {
      unfetchable.push(`${repo} ${row.modelId}:${row.tier} is a pendingArtifact download and is not published yet`);
      continue;
    }
    const byRevision = new Map();
    for (const download of rows) {
      if (download.pendingArtifact === true) continue;
      if (!/^[0-9a-f]{40}$/.test(download.revision ?? "")) continue;
      const entry = byRevision.get(download.revision) ?? { include: [], estimatedBytes: 0, whole: false };
      if ((download.files ?? []).length === 0) entry.whole = true;
      for (const glob of download.files ?? []) if (!entry.include.includes(glob)) entry.include.push(glob);
      entry.estimatedBytes += Number(download.estimatedSizeBytes ?? 0);
      byRevision.set(download.revision, entry);
    }
    if (byRevision.size === 0) {
      unfetchable.push(
        `${repo} is shipped without a pinned revision, and this fetch passes --revision with the `
        + "pinned revision or does not run at all",
      );
      continue;
    }
    for (const [revision, entry] of byRevision) {
      if (seen.has(`${repo}@${revision}`)) continue;
      seen.add(`${repo}@${revision}`);
      // `whole` means at least one row of this repository ships no `files` predicate, so the
      // download IS the snapshot; passing the other rows' globs would fetch strictly less.
      targets.push({
        label,
        repo,
        revision,
        include: entry.whole ? [] : entry.include,
        estimatedBytes: entry.estimatedBytes,
        ...(includeDotfiles ? { includeDotfiles: true } : {}),
      });
    }
  }

  // Not a manifest download: the member's own pinned side artifact (the Qwen edit Lightning distill
  // LoRA) or the row's overlay artifact (SW-F363), whose repository, revision and file the family
  // row pins because neither is a catalog download.
  const side = sideArtifactFor(family, row);
  if (side && !seen.has(`${side.repo}@${side.revision}`)) {
    seen.add(`${side.repo}@${side.revision}`);
    targets.push({
      label: "side artifact", repo: side.repo, revision: side.revision,
      include: side.file ? [side.file] : [], estimatedBytes: 0,
    });
  }
  if (family.bundle) {
    unfetchable.push(`$${family.bundle.env} is a pre-staged loose-file bundle, not a Hugging Face repository`);
  }
  for (const staging of family.stagedEnv ?? []) {
    unfetchable.push(`$${staging.env} names a hand-staged directory, not a Hugging Face repository`);
  }
  return { targets, unfetchable };
}

/**
 * Dotfile exclusions passed on EVERY fetch (sc-22738).
 *
 * `candle-gen-sdxl`'s `collect_files` refuses any file whose name starts with `.` anywhere under a
 * sealed source, so a snapshot that carries the repository's own `.gitattributes` is not loadable
 * at all: the CUDA campaign's two Illustrious bf16 cells died on
 * `sdxl: refusing incomplete or hidden artifact …\.gitattributes` after a whole-snapshot fetch.
 * Nothing any lane loads is a dotfile, so they are excluded from every fetch rather than from the
 * SDXL family's alone.
 *
 * ORDER IS LOAD-BEARING, and the reason is the hub CLI's own argument grammar. The modern `hf`
 * (typer, `list[str]`) APPENDS a repeated option, so both patterns apply; the older
 * `huggingface-cli` (argparse, `nargs="*"`) keeps only the LAST occurrence. The top-level pattern
 * is therefore last: on the old CLI it is the one that survives, and top-level is where a repo's
 * `.gitattributes`/`.gitignore` actually live.
 */
export const HF_DOTFILE_EXCLUDES = Object.freeze(["*/.*", ".*"]);

/**
 * The CLI arguments for ONE fetch of `target` — at most one `--include`.
 *
 * `--revision` is ALWAYS the pinned revision: the whole point of the flag is to land the snapshot
 * the anchor prices, and a fetch that resolved a branch would quietly measure some other artifact.
 *
 * `glob` is a single pattern or `null` for "the whole snapshot". One pattern per invocation is not
 * a style choice — see [`hfDownloadArgvs`].
 */
export function hfDownloadArgv(target, cacheRoot, glob = null) {
  const argv = ["download", target.repo, "--revision", target.revision];
  if (glob !== null) argv.push("--include", glob);
  if (!target.includeDotfiles) {
    for (const pattern of HF_DOTFILE_EXCLUDES) argv.push("--exclude", pattern);
  }
  argv.push("--cache-dir", cacheRoot);
  return argv;
}

/**
 * Every CLI invocation one target needs: ONE PER GLOB (sc-22738).
 *
 * WHY, and it is not defensive programming. This used to pass one `hf download` a repeated
 * `--include` per glob. The modern `hf` CLI declares `include` as a typer `list[str]`, which
 * appends; the `huggingface-cli` spelling it superseded declares it as argparse `nargs="*"`, which
 * keeps only the LAST occurrence. On a runner carrying the older spelling every multi-glob target
 * silently fetched its LAST glob and nothing else — and the CUDA campaign's evidence is three
 * independent confirmations of exactly that, each naming the glob that was NOT last:
 *
 *   - Mage-Flow-Components (`<tier>/text_encoder/*`, `<tier>/vae/*`) landed the VAE and no text
 *     encoder — 12 cells;
 *   - LTX-2.3 (`gemma/*`, `<tier>/*`) landed the tier and no `gemma/` sibling;
 *   - MiniMax-H3 `_ref` (`<tier>/transformer_ref/*`, `<tier>/text_encoder/*`, `<tier>/transformer/*`)
 *     landed the base DiT and no reference partition.
 *
 * Neither single-invocation spelling is safe on both CLIs: `--include a b` is `nargs="*"` on the
 * old one but two POSITIONAL filenames on the new one, which then warns that it is IGNORING
 * `--include` and fetches only `b`. One glob per invocation is identical under both grammars, and
 * the CLI resumes, so the extra invocations cost one repo listing each and re-download nothing.
 */
export function hfDownloadArgvs(target, cacheRoot) {
  if (target.include.length === 0) return [hfDownloadArgv(target, cacheRoot, null)];
  return target.include.map((glob) => hfDownloadArgv(target, cacheRoot, glob));
}

/**
 * One hub `--include` pattern as the CLI applies it: Python `fnmatch` over the repo-relative POSIX
 * path, where `*` also crosses `/` (so `q4/*` selects `q4/text_encoder/model.safetensors`).
 */
export function hubGlobRegExp(glob) {
  let source = "";
  for (let index = 0; index < glob.length; index += 1) {
    const char = glob[index];
    if (char === "*") source += ".*";
    else if (char === "?") source += ".";
    else if (char === "[") {
      const end = glob.indexOf("]", index + 1);
      if (end === -1) { source += "\\["; continue; }
      let body = glob.slice(index + 1, end);
      if (body.startsWith("!")) body = `^${body.slice(1)}`;
      source += `[${body.replace(/\\/g, "\\\\")}]`;
      index = end;
    } else source += char.replace(/[.+^${}()|\\/]/g, "\\$&");
  }
  return new RegExp(`^${source}$`, "s");
}

/** Every regular file (symlinks followed) under `root`, as a POSIX path relative to it. */
async function snapshotRelativeFiles(root) {
  const files = [];
  const visit = async (dir, prefix) => {
    let entries;
    try { entries = await readdir(dir, { withFileTypes: true }); } catch { return; }
    for (const entry of entries) {
      const relative = prefix ? `${prefix}/${entry.name}` : entry.name;
      const child = path.join(dir, entry.name);
      const info = await stat(child).catch(() => null);
      if (info?.isDirectory()) await visit(child, relative);
      else if (info?.isFile()) files.push(relative);
    }
  };
  await visit(root, "");
  return files;
}

/**
 * The globs of one fetch that matched no file in the staged snapshot. A whole-snapshot fetch (no
 * globs) is checked as one pattern that any file satisfies.
 */
export async function unlandedGlobs(snapshot, globs) {
  const files = await snapshotRelativeFiles(snapshot);
  const patterns = globs.length > 0 ? globs : ["*"];
  return patterns.filter((glob) => {
    const pattern = hubGlobRegExp(glob);
    return !files.some((file) => pattern.test(file));
  });
}

/** Files and bytes under one staged snapshot, for the per-anchor log line. */
async function snapshotFileStats(root) {
  let files = 0;
  let bytes = 0;
  const visit = async (dir) => {
    let entries;
    try { entries = await readdir(dir, { withFileTypes: true }); } catch { return; }
    for (const entry of entries) {
      const child = path.join(dir, entry.name);
      if (entry.isDirectory()) { await visit(child); continue; }
      try {
        const info = await stat(child);
        if (info.isFile()) { files += 1; bytes += info.size; }
      } catch { /* a dangling blob symlink counts as neither */ }
    }
  };
  await visit(root);
  return { files, bytes };
}

/**
 * SW-6138: the waits between attempts of one hub fetch (ms): 30 s doubling to 8 min, six attempts
 * and about 15.5 minutes in all. Bounded, so a host that is rate-limited for an hour fails the
 * anchor by name rather than holding the walk.
 */
export const HF_FETCH_BACKOFF_MS = Object.freeze([30_000, 60_000, 120_000, 240_000, 480_000]);

/** Hub CLI output naming a failure worth retrying: a rate limit, a server error or a network fault. */
export const HF_TRANSIENT_PATTERN = /\b429\b|too many requests|rate.?limit|\b50[0234]\b|internal server error|bad gateway|service unavailable|gateway time-?out|connection ?error|connection (?:reset|aborted|refused)|read ?timed? ?out|timed out|temporary failure in name resolution|remote end closed|cannot reach the hub|offline mode|we cannot find the appropriate snapshot/i;

export function hubFailureIsTransient(text) {
  return HF_TRANSIENT_PATTERN.test(String(text ?? ""));
}

/** The last few non-empty lines of hub CLI output, for a one-line reason. */
export function hubOutputTail(text, lines = 3) {
  return String(text ?? "").split("\n").map((line) => line.trim()).filter(Boolean).slice(-lines).join(" | ").slice(0, 400);
}

/**
 * One hub CLI invocation, falling through to the next CLI spelling only when one is MISSING. The
 * child alone gets `HF_DEBUG=1` (huggingface_hub's verbose logging and full tracebacks), so a
 * failure carries the hub's own reason rather than a bare exit code.
 */
export async function runHubFetch(clis, argv, { runCommand = run, env = process.env } = {}) {
  let lastError = null;
  for (const cli of clis) {
    try {
      const { stdout = "", stderr = "" } = (await runCommand(cli, argv, { env: { ...env, HF_DEBUG: "1" } })) ?? {};
      return { ok: true, output: `${stdout}\n${stderr}` };
    } catch (error) {
      lastError = error;
      if (error?.code !== "ENOENT") break;
    }
  }
  if (!lastError || lastError.code === "ENOENT") {
    return { ok: false, missingCli: true, transient: false, output: "", reason: failureReason(lastError ?? new Error("no Hugging Face CLI on PATH")) };
  }
  const output = `${lastError.stdout ?? ""}\n${lastError.stderr ?? ""}\n${lastError.message ?? ""}`;
  return { ok: false, transient: hubFailureIsTransient(output), output, reason: failureReason(lastError) };
}

function isInsideDirectory(parent, child) {
  const relative = path.relative(parent, child);
  return relative !== "" && !relative.startsWith("..") && !path.isAbsolute(relative);
}

/**
 * Unlink verified-corrupt `.safetensors` snapshot entries (and their target HF cache blob under
 * `<cacheRoot>/models--.../blobs/`) before re-running `hf download`.
 *
 * Each path is re-validated immediately before removal so a sibling anchor row in the same run
 * (for example `:optimized` sharing a snapshot with its resident row) never unlinks a file that an
 * earlier fetch already repaired. Paths outside `cacheRoot` are refused.
 */
export async function unlinkCorruptSafetensors(corruptFiles, cacheRoot, {
  log = (line) => process.stdout.write(`${line}\n`),
  key = "",
} = {}) {
  if (!Array.isArray(corruptFiles) || corruptFiles.length === 0 || !cacheRoot) return [];
  const resolvedCacheRoot = await realpath(cacheRoot).catch(() => path.resolve(cacheRoot));
  const cacheRootAbs = path.resolve(cacheRoot);
  const removedSnapshots = [];
  for (const filePath of new Set(corruptFiles)) {
    const absPath = path.resolve(filePath);
    const parentReal = await realpath(path.dirname(absPath)).catch(() => null);
    if (!isInsideDirectory(cacheRootAbs, absPath) && !(parentReal && isInsideDirectory(resolvedCacheRoot, parentReal))) {
      log(`download: ${key} refusing to unlink corrupt file outside cacheRoot ${cacheRoot}: ${filePath}`);
      continue;
    }
    let linkStat;
    try {
      linkStat = await lstat(absPath);
    } catch (error) {
      if (error?.code === "ENOENT") continue;
      throw error;
    }
    const validationError = await validateSafetensorsHeader(absPath);
    if (validationError === null) continue;
    let blobToRemove = null;
    if (linkStat.isSymbolicLink()) {
      const target = await realpath(absPath).catch(async () => {
        const raw = await readlink(absPath).catch(() => null);
        return raw ? path.resolve(path.dirname(absPath), raw) : null;
      });
      if (target && isInsideDirectory(resolvedCacheRoot, target)) {
        const relParts = path.relative(resolvedCacheRoot, target).split(path.sep);
        if (relParts.length === 3 && relParts[0].startsWith("models--") && relParts[1] === "blobs") {
          blobToRemove = target;
        }
      }
    }
    await rm(absPath, { force: true });
    removedSnapshots.push(absPath);
    if (blobToRemove) await rm(blobToRemove, { force: true });
    const rel = path.relative(cacheRootAbs, absPath);
    log(
      `download: ${key} unlinked corrupt safetensors ${rel}`
      + `${blobToRemove ? ` (+ blob ${path.basename(blobToRemove)})` : ""} (${validationError})`,
    );
  }
  return removedSnapshots;
}

/**
 * Fetch every snapshot one `weights_missing` anchor needs into `cacheRoot`, one at a time.
 *
 * Serial on purpose: these are multi-GB transfers on a runner whose link is the bottleneck (the
 * Windows box died at ~150 KB/s inside a single parallel git fetch), and the CLI RESUMES a partial
 * download, so a killed campaign re-runs the same command and pays only for what is missing.
 *
 * A failure NEVER aborts the walk — it comes back as a reason the caller appends to the anchor's
 * `weights_missing` row, exactly as an absent snapshot does today.
 */
export async function fetchAnchorSnapshots(row, models, {
  cacheRoot,
  dryRun = false,
  log = (line) => process.stdout.write(`${line}\n`),
  families = PROVIDER_FAMILIES,
  platform = manifestPlatform(),
  env = process.env,
  runCommand = run,
  clis = HF_CLI_CANDIDATES,
  sleep = (ms) => new Promise((done) => setTimeout(done, ms)),
} = {}) {
  const { targets, unfetchable } = anchorDownloadTargets(row, models, { families, platform });
  if (targets.length === 0) {
    return { fetched: [], failed: unfetchable.length > 0 ? unfetchable.join("; ") : "nothing to fetch", unfetchable };
  }
  const unlinkedSnapshots = dryRun
    ? []
    : await unlinkCorruptSafetensors(row.corruptFiles, cacheRoot, { log, key: row.key });
  const fetched = [];
  for (const target of targets) {
    if (dryRun) {
      log(
        `download: ${row.key} ${target.repo}@${target.revision.slice(0, 8)} would fetch `
        + `${target.include.length > 0 ? `${target.include.length} glob(s): ${target.include.join(" ")}` : "the whole snapshot"}`
        + `${target.estimatedBytes > 0 ? ` (~${target.estimatedBytes} bytes)` : ""}`,
      );
      fetched.push({ ...target, dryRun: true });
      continue;
    }
    const staged = snapshotPath(cacheRoot, target.repo, target.revision);
    const stagedAbs = path.resolve(staged);
    const unlinkedInTarget = unlinkedSnapshots
      .filter((filePath) => isInsideDirectory(stagedAbs, filePath))
      .map((filePath) => ({
        absolute: filePath,
        relativePosix: path.relative(stagedAbs, filePath).split(path.sep).join("/"),
      }));
    // One invocation per glob -- see `hfDownloadArgvs`. Every one of them must land: a target whose
    // second glob failed is exactly as unloadable as one whose first did.
    //
    // SW-6138 (run 46124090866): a zero exit is not a landed fetch. For a commit-hash revision,
    // huggingface_hub's `snapshot_download` answers a failed Hub API call -- a 429 rate limit, a 5xx,
    // a dropped connection -- by RETURNING the existing local snapshot folder unchanged, so a
    // snapshot already holding another tier "succeeds" with nothing fetched: krea_2_turbo landed
    // `q4/transformer/*` and none of its five later globs, and z_image_turbo's `q4/*` landed nothing,
    // every invocation exiting 0, on a host that was uploading models at the time. So each glob is
    // checked for a landed file right after its invocation, and a transient failure (that silent
    // no-op, or a non-zero exit whose output names a 429/5xx/connection fault) is retried with
    // bounded exponential backoff (`HF_FETCH_BACKOFF_MS`). The fetch child alone runs with
    // `HF_DEBUG=1`, so the hub's own reason is in the output this quotes.
    for (const [index, argv] of hfDownloadArgvs(target, cacheRoot).entries()) {
      const glob = target.include[index] ?? null;
      const globPattern = glob === null ? null : hubGlobRegExp(glob);
      const expectedRepairs = unlinkedInTarget.filter(
        (entry) => globPattern === null || globPattern.test(entry.relativePosix),
      );
      let outcome = null;
      for (let attempt = 1; attempt <= HF_FETCH_BACKOFF_MS.length + 1; attempt += 1) {
        outcome = await runHubFetch(clis, argv, { runCommand, env });
        if (outcome.missingCli) break;
        const unlanded = outcome.ok ? await unlandedGlobs(staged, glob === null ? [] : [glob]) : [];
        const stillMissingRepairs = [];
        if (outcome.ok && unlanded.length === 0) {
          for (const entry of expectedRepairs) {
            if (!(await isFile(entry.absolute))) stillMissingRepairs.push(entry.relativePosix);
          }
        }
        if (outcome.ok && unlanded.length === 0 && stillMissingRepairs.length === 0) break;
        if (outcome.ok) {
          outcome = {
            ok: false, transient: true, output: outcome.output,
            reason: unlanded.length > 0
              ? `the hub CLI exited 0 but no file matching ${unlanded.join(" ")} is under ${staged}; huggingface_hub returns an existing snapshot unchanged when its Hub API call fails`
              : `the hub CLI exited 0 but unlinked corrupt weight(s) ${stillMissingRepairs.join(", ")} did not re-land under ${staged}; huggingface_hub returns an existing snapshot unchanged when its Hub API call fails`,
          };
        }
        if (!outcome.transient || attempt > HF_FETCH_BACKOFF_MS.length) break;
        const wait = HF_FETCH_BACKOFF_MS[attempt - 1];
        log(`download: ${row.key} ${target.repo}@${target.revision.slice(0, 8)} ${glob ?? "(whole snapshot)"}: transient hub failure on attempt ${attempt}/${HF_FETCH_BACKOFF_MS.length + 1} (${outcome.reason}${outcome.output ? `; hub said: ${hubOutputTail(outcome.output)}` : ""}); retrying in ${Math.round(wait / 1000)}s`);
        await sleep(wait);
      }
      if (!outcome.ok) {
        return {
          fetched,
          failed: `${target.repo}@${target.revision.slice(0, 8)}: ${outcome.reason}`
            + `${outcome.transient ? ` (still failing after ${HF_FETCH_BACKOFF_MS.length + 1} attempts with backoff; check this host's Hub rate limit, connectivity and free space on ${cacheRoot})` : ""}`
            + `${outcome.output ? `; hub said: ${hubOutputTail(outcome.output)}` : ""}`,
          unfetchable,
        };
      }
    }
    const stats = await snapshotFileStats(staged);
    log(`download: ${row.key} ${target.repo}@${target.revision.slice(0, 8)} ${stats.files} files, ${stats.bytes} bytes`);
    fetched.push({ ...target, ...stats });
  }
  return { fetched, failed: null, unfetchable };
}

/**
 * `max_width` from a checkout's `rustfmt.toml`, or the rustfmt default when it declares none.
 *
 * Read rather than hard-coded so [`packagedSourceEntry`] keeps writing whatever the checked-in
 * config says, which is the property the deleted "let rustfmt decide" comment was protecting.
 */
export function rustfmtMaxWidth(config) {
  const declared = /^\s*max_width\s*=\s*(\d+)\s*$/m.exec(config ?? "");
  return declared ? Number(declared[1]) : 100;
}

/**
 * One `PACKAGED_MEMORY_ANCHOR_SOURCES` tuple, in the shape rustfmt would give it.
 *
 * The width rule lives HERE rather than in the `rustfmt` pass that follows the append (sc-22738).
 * It used to be delegated: the appender wrote the `include_str!` on one line and `formatRustSource`
 * wrapped it if `max_width` demanded. That delegation silently stopped working when this campaign
 * pushed the array past 128 entries — rustfmt bails out of an over-large item and copies it through
 * verbatim, so it stopped wrapping, stopped enforcing indentation inside the array, and reported
 * the file clean either way. `cargo fmt --check` stayed green because rustfmt accepts what it
 * declines to touch, so nothing red; the array simply drifted into two shapes at once, and the
 * canary was this file's own "long-named corpus" test. rustfmt is still run afterwards — it formats
 * the rest of the file — but the tuple's shape no longer depends on rustfmt reaching it.
 */
export function packagedSourceEntry(relativePath, maxWidth = 100) {
  const oneLine = `        include_str!("../../../${relativePath}"),`;
  const macro = oneLine.length <= maxWidth
    ? [oneLine]
    : ["        include_str!(", `            "../../../${relativePath}"`, "        ),"];
  return ["    (", `        "${relativePath}",`, ...macro, "    ),"].join("\n");
}

/** Append one evidence corpus to the Rust loader's compiled-in list, idempotently. */
export function appendPackagedSource(source, relativePath, maxWidth = 100) {
  const start = source.indexOf("PACKAGED_MEMORY_ANCHOR_SOURCES: &[(&str, &str)] = &[");
  if (start === -1) fail(`${PACKAGED_SOURCES_PATH} no longer declares PACKAGED_MEMORY_ANCHOR_SOURCES`);
  const end = source.indexOf("\n];", start);
  if (end === -1) fail("PACKAGED_MEMORY_ANCHOR_SOURCES is not terminated by `];`");
  // Idempotence is decided INSIDE the list, not over the whole file (sc-22738). Scanning the file
  // made any other mention of the path — a doc comment, a test fixture that cites the corpus it
  // exercises — read as "already packaged", and the append then silently did nothing: the corpus
  // stayed out of the Rust loader while the run reported success, and the store's own handshake
  // rejected every row derived from it. Caught by this story's own adapter fixture, which names
  // the very corpus it was about to package.
  const block = source.slice(start, end);
  if (block.includes(`"${relativePath}"`)) return source;
  const entry = packagedSourceEntry(relativePath, maxWidth);
  // IN SORTED POSITION, not at the end (sc-22738). `memory_anchor.rs` asserts the compiled-in list
  // stays sorted, and appending blindly only happened to hold while every new corpus landed under
  // `docs/generated/`. This campaign's corpora live under `docs/calibration/sc-22738/`, which sorts
  // BEFORE every `docs/generated/` entry — so an append put the list out of order and the next
  // `cargo test -p sceneworks-core` reds on a commit the runner had already made.
  const successor = [...block.matchAll(/^ {8}"([^"]+)",$/gm)].find(
    (match) => match[1] > relativePath,
  );
  if (!successor) return `${source.slice(0, end)}\n${entry}${source.slice(end)}`;
  // Back up from the successor's path line to the `    (` that opens its tuple.
  const opener = block.lastIndexOf("    (\n", successor.index);
  if (opener === -1) fail("PACKAGED_MEMORY_ANCHOR_SOURCES entry is not a `    (` tuple");
  const at = start + opener;
  return `${source.slice(0, at)}${entry}\n${source.slice(at)}`;
}

/**
 * The edition `rustfmt` is invoked with, bound to `rustfmt.toml` by a test.
 *
 * `cargo fmt` passes the workspace edition explicitly; a bare `rustfmt` would fall back to the
 * config file's, so the two are stated in one place and asserted equal rather than left to drift.
 */
export const RUSTFMT_EDITION = "2021";

/**
 * Format one Rust file in place with `rustfmt`, or fail the run.
 *
 * A campaign host always has the toolchain the same run builds with, so an absent or failing
 * `rustfmt` is a broken host, not a condition to route around: formatting silently skipped would
 * put the tree back in the state this exists to prevent.
 */
export async function formatRustSource(file) {
  try {
    // `cwd` is the file's directory so `rustfmt.toml` is discovered from its ancestors, exactly as
    // `cargo fmt` resolves it for the crate.
    await run("rustfmt", ["--edition", RUSTFMT_EDITION, file], { cwd: path.dirname(file) });
  } catch (error) {
    fail(`rustfmt could not format ${file}: ${error.message}`);
  }
}

/**
 * Package `relativePath` into [`PACKAGED_SOURCES_PATH`] and leave the file rustfmt-stable.
 *
 * A one-line tuple fits `max_width = 100` only while the corpus name is short:
 * `docs/calibration/sc-22738/flux2-dev-bf16-mlx-exceeded-evidence.json` makes the `include_str!`
 * line 101 columns and must be wrapped, so a runner that wrote it flat red the `parity-rust` lane's
 * `cargo fmt --check` — on a tree it had already pushed. Earlier commits passed only because their
 * names happened to be a few characters shorter.
 *
 * [`packagedSourceEntry`] applies that width rule against the `max_width` this checkout's
 * `rustfmt.toml` declares, so a config change still lands, and the shape no longer depends on
 * rustfmt reaching an array it now bails out of. rustfmt is still run over the written file, for
 * everything else in it.
 *
 * Returns whether the file changed; a corpus already packaged rewrites (and reformats) nothing.
 */
export async function writePackagedSource(root, relativePath) {
  const file = path.join(root, PACKAGED_SOURCES_PATH);
  const source = await readFile(file, "utf8");
  const config = await readFile(path.join(root, "rustfmt.toml"), "utf8").catch(() => "");
  const appended = appendPackagedSource(source, relativePath, rustfmtMaxWidth(config));
  if (appended === source) return false;
  await writeFile(file, appended);
  await formatRustSource(file);
  return true;
}

/**
 * The two Rust builder stages' evidence-copy blocks, and the line that opens each of them.
 *
 * Every `include_str!` `memory_anchor.rs` compiles in must ALSO be copied into both Docker builder
 * contexts, or `docker build` breaks while `cargo build` on a checkout stays green — the two see
 * different trees. `scripts/platform-review-contracts.test.mjs` ("Rust Docker builders copy every
 * production generated embed from sceneworks-core") asserts exactly that, counting the corpus's
 * `COPY <dir>/ ./<dir>/` line twice. `appendPackagedSource` added the embed and left the Dockerfile
 * alone, so every anchor commit — a completed capture's as much as a hard stop's — landed a red tree
 * that had to be repaired by hand afterwards (PR #2759 and the bernini q4 seed both did).
 */
export const DOCKERFILE_PATH = "docker/rust.Dockerfile";
export const DOCKERFILE_EMBED_ANCHOR = "COPY docs/generated/memory-calibration-evidence.json ./docs/generated/";

/**
 * `dockerfile` with `relativePath`'s CAMPAIGN DIRECTORY copied into BOTH builder stages, idempotently.
 *
 * One line per campaign, not per corpus. The per-corpus form this replaced grew a layer per ingested
 * anchor, and sc-22738's 112 anchors carried the `builder` stage to 141 `RUN|COPY|ADD` instructions
 * — past Docker's overlay layer limit (~125). The `parity-docker` lane then failed to *prepare* the
 * build, `max depth exceeded` at layer 126/143, with nothing wrong in the tree. A campaign directory
 * is append-only immutable evidence, so copying it whole costs the layer no extra invalidation, and
 * an ingest into an already-copied campaign now rewrites the Dockerfile not at all.
 *
 * Placement follows the lines already there rather than inventing an order: after the last
 * `docs/<kind>/` line of the same family, else at the end of the block. The block is the contiguous
 * run of `COPY` lines around each occurrence of [`DOCKERFILE_EMBED_ANCHOR`], which is the one embed
 * both stages have carried since the file was written.
 *
 * Fails when the two blocks cannot be found: a Dockerfile this cannot read must red the run rather
 * than silently commit an embed the image will not carry.
 */
export function insertEvidenceCopy(dockerfile, relativePath) {
  const directory = relativePath.slice(0, relativePath.lastIndexOf("/") + 1);
  // Fail-closed: only a campaign directory may be collapsed. `docs/generated/` is deliberately
  // per-file — it also holds the churning `memory-matrix.json`, and copying that directory whole
  // would invalidate the layer (and rebuild the ~275-crate graph) on every selector edit.
  if (!/^docs\/calibration\/[^/]+\/$/.test(directory)) {
    fail(`${relativePath} is not a docs/calibration/<campaign>/ corpus; its COPY line is not this function's to write`);
  }
  const entry = `COPY ${directory} ./${directory}`;
  const lines = dockerfile.split("\n");
  const anchors = lines.flatMap((line, index) => (line === DOCKERFILE_EMBED_ANCHOR ? [index] : []));
  if (anchors.length !== 2) {
    fail(
      `${DOCKERFILE_PATH} carries ${anchors.length} "${DOCKERFILE_EMBED_ANCHOR}" lines, not the two `
        + "builder stages this run must copy the new evidence into",
    );
  }
  const family = `COPY ${directory.split("/").slice(0, 2).join("/")}/`;
  // Last block first: an insertion shifts every LATER index, never an earlier one.
  for (const anchor of [...anchors].reverse()) {
    let start = anchor;
    while (start > 0 && lines[start - 1].startsWith("COPY ")) start -= 1;
    let end = anchor;
    while (end + 1 < lines.length && lines[end + 1].startsWith("COPY ")) end += 1;
    if (lines.slice(start, end + 1).includes(entry)) continue;
    let at = null;
    for (let index = start; index <= end; index += 1) {
      if (lines[index].startsWith(family)) at = index + 1;
    }
    lines.splice(at ?? end + 1, 0, entry);
  }
  return lines.join("\n");
}

/** Anchors already ingested under the campaign directory, keyed by anchor key. */
export async function capturedInCampaign(root, campaignDir) {
  const captured = new Map();
  let entries;
  try {
    entries = await readdir(path.join(root, campaignDir));
  } catch {
    return captured;
  }
  for (const name of entries) {
    if (!name.endsWith("-evidence.json")) continue;
    let bundle;
    try {
      bundle = JSON.parse(await readFile(path.join(root, campaignDir, name), "utf8"));
    } catch {
      continue;
    }
    for (const record of bundle.records ?? []) {
      const target = record.target ?? {};
      if (target.modelId && target.tier && record.backend) {
        captured.set(
          recordAnchorKey(target.modelId, target.tier, record.backend, target.anchorRegime, target.transformerVariant, target.decoder),
          `${campaignDir}/${name}`,
        );
      }
    }
  }
  return captured;
}

// ---------------------------------------------------------------------------------------------
// Process plumbing
// ---------------------------------------------------------------------------------------------

/**
 * How long the runner waits after its own SIGTERM before escalating to SIGKILL (sc-22738).
 *
 * The same shape the guard's `--term-grace` has, and for the same reason: a capture that is
 * shutting down cleanly gets a moment to do it, one that is wedged does not get to keep the box.
 * On Windows there is only one step — see `stopProcessTree`.
 */
export const RUNNER_STOP_GRACE_SECONDS = 15;

/**
 * Stop a spawned probe AND EVERYTHING IT SPAWNED (sc-22738, run 34356681566).
 *
 * `child.kill()` signals the immediate child alone. That is not enough here: the child is the
 * capture harness, and the process actually holding the GPU is the memory adapter IT spawned. When
 * run 34356681566 was finally cancelled after 19h43m on one cell, the runner's own cleanup had to
 * reap `node`, `memory-candle-adapter`, `conhost` and `nvidia-smi` as orphans — and an adapter left
 * alive poisons every following cell's peak (see `contaminatedHostHalt`).
 *
 * POSIX: the capture is spawned `detached`, which makes it a process-GROUP leader, so the negative
 * pid reaches the adapter too, and TERM→KILL escalates.
 *
 * Windows: there is no process group to signal — `os.kill` supports only `CTRL_C_EVENT` and
 * `CTRL_BREAK_EVENT` for another process, and node's `kill()` is `TerminateProcess` on the child
 * alone, which is exactly how an adapter survives its parent. `taskkill /T` walks the tree; `/F` is
 * unconditional because a console-less child honours no graceful signal from another process
 * there. So on Windows BOTH steps of the escalation are the same unconditional tree kill, and the
 * grace period buys nothing — stated here rather than discovered on a wedged runner.
 */
export function stopProcessTree(child, signal, { detached = false, platform = process.platform, spawnProcess = spawn } = {}) {
  if (!child?.pid || child.exitCode !== null || child.signalCode !== null) return false;
  try {
    if (platform === "win32") {
      spawnProcess("taskkill", ["/PID", String(child.pid), "/T", "/F"], { stdio: "ignore" })
        .on("error", () => {});
    } else {
      process.kill(detached ? -child.pid : child.pid, signal);
    }
    return true;
  } catch {
    // ESRCH (already gone) and EPERM (not ours) are both "nothing left to stop here": the caller's
    // job is to stop waiting, not to succeed at signalling.
    return false;
  }
}

/**
 * @param {object} [options]
 * @param {number|null} [options.timeoutMs] wall-clock bound on the child, or null for none. On
 *   expiry the whole process TREE is stopped (`stopProcessTree`) and the promise rejects with an
 *   error carrying `timedOut: true` and `timeoutMs`, so a caller can tell a bound it imposed from
 *   a failure the child reported.
 */
export function run(command, args, { cwd = ROOT, env = process.env, log = null, detached = false, input = null, timeoutMs = null } = {}) {
  return new Promise((resolve, reject) => {
    // windowsHide: on Windows a `detached` child gets its own console, which Windows Terminal
    // opens as a visible window for every capture attempt; the capture needs no console window.
    const child = spawn(command, args, metalLeaseChildOptions({ cwd, env, stdio: [input === null ? "ignore" : "pipe", "pipe", "pipe"], detached, windowsHide: true }));
    if (input !== null) child.stdin.end(input);
    let stdout = "";
    let stderr = "";
    let timedOut = false;
    const timers = [];
    const clearTimers = () => { for (const timer of timers) clearTimeout(timer); timers.length = 0; };
    const timeoutError = () => Object.assign(
      new Error(`${[command, ...args].join(" ")} exceeded its ${Math.round(timeoutMs / 1000)}s wall-clock budget and was stopped`),
      { stdout, stderr, timedOut: true, timeoutMs },
    );
    if (timeoutMs !== null) {
      timers.push(setTimeout(() => {
        timedOut = true;
        log?.write(`\nRUNNER STOP: ${Math.round(timeoutMs / 1000)}s wall-clock budget elapsed; stopping the probe's process tree\n`);
        stopProcessTree(child, "SIGTERM", { detached });
        timers.push(setTimeout(() => stopProcessTree(child, "SIGKILL", { detached }), RUNNER_STOP_GRACE_SECONDS * 1000));
        // Last resort: a grandchild that survived BOTH steps can hold the stdio pipes open, and
        // `close` would then never fire — which is the very hang this bound exists to end. Settle
        // anyway, so the walk moves to the next cell instead of waiting on a process it cannot kill.
        timers.push(setTimeout(() => reject(timeoutError()), RUNNER_STOP_GRACE_SECONDS * 2 * 1000));
      }, timeoutMs));
    }
    child.stdout.on("data", (chunk) => { stdout += chunk; log?.write(chunk); });
    child.stderr.on("data", (chunk) => { stderr += chunk; log?.write(chunk); });
    child.on("error", (error) => { clearTimers(); reject(error); });
    child.on("close", (code, signal) => {
      clearTimers();
      if (timedOut) reject(timeoutError());
      else if (code === 0) resolve({ stdout, stderr });
      else reject(Object.assign(new Error(`${[command, ...args].join(" ")} exited ${code ?? signal}\n${stderr.slice(-4000)}`), { stdout, stderr, code }));
    });
  });
}

async function git(args, cwd = ROOT) {
  return (await run("git", args, { cwd })).stdout.trim();
}

async function gitIsClean(cwd) {
  return (await git(["status", "--porcelain"], cwd)) === "";
}

async function assertOutsideRepo(dir, repo) {
  const relation = path.relative(await realpath(repo), await realpath(dir));
  if (!relation || (!relation.startsWith("..") && !path.isAbsolute(relation))) {
    fail(`${dir} is inside the checkout ${repo}; the harness refuses in-tree output`);
  }
}

class Log {
  constructor(file) { this.file = file; this.chunks = []; }
  write(chunk) { this.chunks.push(String(chunk)); }
  async flush() { await writeFile(this.file, this.chunks.join("")); }
}

function stamp() {
  return new Date().toISOString().replace(/[:.]/g, "-");
}

// ---------------------------------------------------------------------------------------------
// Physical containment (sc-22738)
// ---------------------------------------------------------------------------------------------

export const WATCHDOG = "scripts/memory-calibration-watchdog.py";

/**
 * The SC-18946 incident: the kernel-maintained physical footprint the q4 f305 LTX-2.3 provider
 * reached on a 128 GiB host before the host watchdog panicked. The one place this runner states
 * it; the MLX adapter declares the same figure as `LTX_Q4_F305_CRASH_FOOTPRINT_BYTES`
 * (`crates/sceneworks-memory-adapter/src/bin/mlx.rs`), and a test binds the two.
 */
export const LTX_Q4_F305_CRASH_FOOTPRINT_BYTES = 96_970_084_480;

/**
 * The MLX lane's fixed unified-memory reserve, 2 GiB
 * (`sceneworks_core::memory_anchor::LEGACY_UNIFIED_FALLBACK_RESERVE_GB`, the reserve the worker's
 * `live_request_budget` and the adapter's LTX admission both present as `reserved_headroom_bytes`).
 * The guard uses it twice: as the margin under the incident footprint and as the absolute OS floor
 * on whole-host free memory. Bound to the Rust declaration by a test.
 */
export const UNIFIED_RESERVE_BYTES = 2 * 1024 * 1024 * 1024;

/**
 * How long the adapter gets to answer a `probe` before the runner stops it (sc-22738).
 *
 * A probe reads host memory and prints one JSON line; it takes seconds. Five minutes is not a
 * budget, it is a wedge ceiling — generous enough that a cold GPU-runtime init on a loaded box is
 * never mistaken for a hang, finite so that one cannot hold the walk open indefinitely.
 */
export const ADAPTER_PROBE_TIMEOUT_SECONDS = 300;

/**
 * The adapter's own host probe — the same `probe` action the harness runs first inside every
 * capture — so the ceilings below come from the figures the record will carry, not from a second
 * reading of the host. `memoryBytes` is required of every adapter; `wiredLimitBytes` is what the
 * MLX adapter resolves from host policy and is required when the anchor is an MLX one — the candle
 * adapter reports none, and on Darwin its capture is guarded from the host figure alone.
 */
export async function probeAdapter(command, { cwd = ROOT, env = process.env, wiredLimitRequired = true, timeoutSeconds = ADAPTER_PROBE_TIMEOUT_SECONDS } = {}) {
  let stdout;
  try {
    // sc-22738: bounded for the same reason the capture is. This is the OTHER adapter process a
    // cell starts, it runs BEFORE the guard exists (its answer is what derives the guard's
    // ceilings), and an adapter that wedged in GPU-runtime init here would hang the walk on cell 1
    // with nothing to stop it. Named as a probe failure rather than a wall-clock stop: nothing was
    // rendered, and `runtime_budget_exceeded` would state a render budget that never applied.
    ({ stdout } = await run(command[0], command.slice(1), {
      cwd, env, input: `${JSON.stringify({ action: "probe" })}\n`, timeoutMs: Math.ceil(timeoutSeconds * 1000),
    }));
  } catch (error) {
    if (error.timedOut) fail(`adapter probe did not answer within ${timeoutSeconds}s; the probe was stopped`);
    throw error;
  }
  const hardware = JSON.parse(stdout).hardware;
  const positive = (field) => Number.isSafeInteger(hardware?.[field]) && hardware[field] > 0;
  if (!positive("memoryBytes")) fail("adapter probe reported no positive hardware.memoryBytes");
  if (hardware.wiredLimitBytes !== undefined || wiredLimitRequired) {
    if (!positive("wiredLimitBytes")) fail("adapter probe reported no positive hardware.wiredLimitBytes");
    if (hardware.wiredLimitBytes > hardware.memoryBytes) fail("adapter probe reported a wired ceiling above host memory");
  }
  return hardware;
}

/**
 * The two ceilings the guard runs with, derived from the probe and the incident:
 *
 * * `maxFootprintBytes` — the guarded group's physical-footprint hard stop — is the SMALLER of the
 *   incident footprint less the unified reserve and host memory less the unified reserve. The
 *   incident term is what keeps the kill line under 96,970,084,480 bytes on any host large enough
 *   to reach it (sc-22738 review).
 * * `minMemoryFreeBytes` — the whole-host free floor — is the unified reserve, an ABSOLUTE OS
 *   reserve independent of the wired limit. The watchdog compares it against `memory_pressure`'s
 *   whole-host free reading, which the guarded group's own footprint reduces: a floor of
 *   `memoryBytes − wiredLimitBytes` would have turned the per-group ceiling into a cap on TOTAL
 *   host use and killed a group at the ceiling less the host baseline (sc-22738 review).
 *
 * `wiredLimitBytes` is NOT a term in either ceiling. It is a Metal-buffer ceiling; the watchdog
 * samples the kernel's `phys_footprint`, which counts every non-Metal page the process owns too,
 * so the two quantities are not comparable. On this 128 GiB host the wired limit (87,044,670,532)
 * as a hard stop killed `flux2_dev:bf16` at 87,140,069,928 bytes and 660 s — an anchor the same
 * host had already rendered to completion unguarded. The probe still reports and records it (it is
 * how the MLX lane's own admission reasons about device memory); it is advisory here, never a kill
 * line (sc-22738, measured 2026-09-06).
 */
/**
 * The per-probe WALL-CLOCK budget, in minutes, by lane (sc-22738, 2026-09-07; re-based 2026-09-08).
 *
 * WHY A BUDGET AT ALL. The guard's ceilings bound a probe that CLIMBS. They say nothing about one
 * that stops climbing, and a stopped-climbing probe is indistinguishable from a wedged one from
 * the outside: `scail2_14b:bf16:mlx` sat at a flat 93.5 GB against the 94.82 GB kill line, the
 * adapter's main thread parked in `mlx::core::eval` → `waitUntilSignaledValue`. The watchdog has
 * supported `--max-runtime-seconds` since it was written; nothing passed it, so every probe ran
 * unbounded in time.
 *
 * WHAT THAT FLAT LINE ACTUALLY WAS (sc-22738, diagnosed 2026-09-08). Not a wedge. A video arm
 * USED TO render its clip THREE times per capture — the measured render, a clean warm control and
 * a warm repeat (the determinism envelope every video arm carried) — and a SCAIL-2 render is a 14B
 * DiT at 832x480x77 under CFG (two DiT forwards per step) whose main thread waits on the GPU at
 * the per-step `eval` by design (`mlx-gen-scail2/src/generate.rs`). The ONE unbudgeted
 * `scail2_14b:bf16:mlx` capture on record COMPLETED, rendering all 80 decoded frames, in 8,709 s
 * (2026-09-06, `calib-mlx/campaign.log`). Since 2026-09-08 a video capture is ONE measured render
 * (`crates/sceneworks-memory-adapter/src/lib.rs`, `VIDEO_WARM_PASSES`): the anchor's peaks come
 * from the first render, and the warm passes cost 2x the render on video.
 * A 90-minute budget then stopped the same cell at every tier with the GPU at 99–100% device
 * utilization, the footprint oscillating ±90 MB on a 4–6 s cadence and no GPU fault in the system
 * log: the budget, not the render, was what ended those probes. The `providerPhase` field of the
 * watchdog stream is `null` for EVERY anchor because the runner passes no
 * `--provider-phase-profile`; it is not a progress signal and its absence proves nothing.
 *
 * THE BASIS. The evidence corpus states no wall clock (`durationSeconds` and every other
 * duration/elapsed field are ABSENT from `docs/calibration/sc-22738/*.json`), so the budgets rest
 * on the longest COMPLETED capture each lane has witnessed, `WITNESSED_CAPTURE_SECONDS`:
 *
 *   * video: 4,470 s PER RENDER (sc-22738, re-based 2026-09-08). A video capture is now ONE
 *     measured render (`sceneworks_memory_adapter::VIDEO_WARM_PASSES`): the three-render cycle
 *     that produced the earlier 8,709 s witness — measured render, clean warm control, warm repeat
 *     — no longer runs on the video lane, so the witnesses are read per render. Three witnesses,
 *     all three-render captures, recorded in `VIDEO_RENDER_WITNESSES_SECONDS`:
 *       - `scail2_14b:bf16:mlx` completed in 8,709 s → 2,903 s per render (2026-09-06);
 *       - `wan_2_2_t2v_14b:bf16:mlx` completed in 13,411 s → 4,470 s per render, the longest
 *         COMPLETED dense render on file and this lane's witness;
 *       - `wan_2_2_t2v_14b:q4:mlx` exceeded a 16,200 s budget WITHOUT finishing → more than
 *         5,400 s per render, a lower bound, not a completion: the packed tier dequantizes per
 *         step and is slower than dense (`VIDEO_RENDER_LOWER_BOUND_SECONDS`).
 *     (The earlier basis, 4,161 s for `ltx_2_3:q4:mlx` from consecutive `capturedAt` deltas, was a
 *     cycle bound for a lighter model; it under-read SCAIL-2 by 2.1x and the 150-minute budget it
 *     produced cleared the witness by 3%.)
 *   * image: 847 s — the `bernini_image:q8:mlx` capture→commit cycle (07:13:26 after q4's
 *     06:59:19 on 2026-09-07), read the same way. Unchanged: the image lane still runs its two
 *     warm passes.
 *
 * So: 165 minutes (9,900 s) for video is 2.2x the witnessed 4,470 s dense render and 1.83x the
 * 5,400 s packed-tier lower bound — the same 1.8x margin policy as before, applied to the longest
 * per-render figure on file rather than to a completed one alone, because the one render that did
 * NOT complete is the one the budget exists for; 60 minutes for image is 4.2x the longest image
 * cycle on file. Both are backstops against a wedge, not schedule targets — a budget tight enough
 * to argue about is converting slow renders into re-runs, which is exactly what the 90-minute
 * campaign did three times over.
 *
 * The cost of being wrong is bounded BY DESIGN and asymmetric on purpose: a runtime stop records no
 * bound and leaves the cell `runnable`, so too tight a budget costs a re-run, while too loose a one
 * costs only operator time. `--probe-budget-minutes` overrides the table for a run — `N` for both
 * lanes, or `video=N` / `image=N` to raise ONE of them — and is honored as given; a run launched
 * below its lane's default is told so in the stop reason (`runtimeBudgetExceededReason`), because a
 * stop under such a budget is not evidence of a stall.
 *
 * THE BOUND IS NOW A HARD KILL ON EVERY LANE, AND THE WITNESS SET HAD TO CATCH UP (sc-22738 review,
 * 2026-09-10). Before the runner's own backstop the budget reached no candle probe at all, so it
 * cost nothing that all three video witnesses were `:mlx`. It does now: `probeTimeoutMs` kills a
 * candle video probe at exactly 9,900 s. A kill line extrapolated from one backend onto a lane with
 * no witness of its own is not a safe default, so the CANDLE video renders run 34356681566 did
 * complete are recorded below beside the MLX ones (branch
 * `story/sc-22738-candle-evidence-34356681566`, the 20 anchors that campaign committed before it
 * wedged): consecutive `capturedAt` deltas of 300 s, 285 s and 446 s for the three
 * `ltx_2_5:*:candle` cells on 2026-09-09 — the same reading the image witness is taken from, and an
 * UPPER bound on the render, since a cycle also carries that cell's ingest → extract → stamp →
 * matrix → commit. The candle video lane is therefore an order of magnitude faster than the MLX
 * one, 165 minutes clears its longest completed cycle by 22x, and the 19h43m
 * `scail2_14b:bf16:candle` cell that the backstop was written for was a WEDGE, not a slow render.
 *
 * The figures stay at 165/60 for both lanes on that evidence. What is NOT witnessed on the candle
 * lane is the heavy end — `scail2_14b`, `wan_2_2_i2v_14b`, `wan_2_2_t2v_14b` are 14B DiTs at
 * 480p/720p and no candle render of one has ever completed. So every stop names the longest
 * completed capture on the STOPPED CELL'S OWN backend and the cell it was read from — 446 s from an
 * `ltx_2_5` capture is visibly not evidence about a 14B DiT — and every stop at or above the lane
 * default names the exact `--probe-budget-minutes <lane>=N` that raises that lane
 * (`runtimeBudgetExceededReason`). Raising it needs no source edit: the campaign workflow carries a
 * `probe_budget_minutes` dispatch input straight through to the flag.
 */
export const WITNESSED_CAPTURE_SECONDS = { video: 4_470, image: 847 };
/**
 * The per-render witnesses the video figure above is read from (sc-22738, 2026-09-08; candle cells
 * added 2026-09-10). `perRenderSeconds` is the capture's wall clock over its renders — three for
 * the MLX cells, which predate the one-render video contract, one for the candle cells, which
 * already captured a single render. `completed: false` marks a lower bound: the capture hit its
 * budget with the render unfinished.
 *
 * `basis` says how each figure was read, because they are not the same measurement: `campaign log`
 * is a capture's own wall clock, `capture→capture cycle` is the delta between consecutive
 * `capturedAt` stamps and therefore an UPPER bound on the render inside it.
 */
export const VIDEO_RENDER_WITNESSES_SECONDS = Object.freeze([
  { cell: "scail2_14b:bf16:mlx", captureSeconds: 8_709, renders: 3, perRenderSeconds: 2_903, completed: true, basis: "campaign log" },
  { cell: "wan_2_2_t2v_14b:bf16:mlx", captureSeconds: 13_411, renders: 3, perRenderSeconds: 4_470, completed: true, basis: "campaign log" },
  { cell: "wan_2_2_t2v_14b:q4:mlx", captureSeconds: 16_200, renders: 3, perRenderSeconds: 5_400, completed: false, basis: "campaign log" },
  // Run 34356681566, 2026-09-09 (UTC): lens_turbo:q4:candle 14:34:15 → 14:39:15 → 14:44:00 →
  // 14:51:26. The first delta also covers whatever the walk refused between those two cells; the
  // other two bracket one cell each.
  { cell: "ltx_2_5:bf16:candle", captureSeconds: 300, renders: 1, perRenderSeconds: 300, completed: true, basis: "capture→capture cycle" },
  { cell: "ltx_2_5:q4:candle", captureSeconds: 285, renders: 1, perRenderSeconds: 285, completed: true, basis: "capture→capture cycle" },
  { cell: "ltx_2_5:q8:candle", captureSeconds: 446, renders: 1, perRenderSeconds: 446, completed: true, basis: "capture→capture cycle" },
]);
/**
 * The capture→capture cycles the image figure above is read from (sc-22738; candle cell added
 * 2026-09-10). Same reading as the video candle rows: the delta between two consecutive
 * `capturedAt` stamps, an UPPER bound on the capture inside it.
 */
export const IMAGE_CAPTURE_WITNESSES_SECONDS = Object.freeze([
  // 06:59:19 → 07:13:26 on 2026-09-07 (`bernini_image:q4:mlx` → `:q8:mlx`).
  { cell: "bernini_image:q8:mlx", cycleSeconds: 847, completed: true, basis: "capture→capture cycle" },
  // Run 34356681566: 15:07:06 → 15:11:05 on 2026-09-09 (`qwen_image_edit_2511:q4:candle` → `:q8:`).
  { cell: "qwen_image_edit_2511:q8:candle", cycleSeconds: 239, completed: true, basis: "capture→capture cycle" },
]);

/**
 * The backends that have a COMPLETED capture behind this lane's budget (sc-22738 review), and that
 * lane's longest completed figure for each of them.
 *
 * A backend with no entry here is running under a kill line extrapolated from someone else's
 * hardware — which is what every candle cell was until run 34356681566's own committed anchors were
 * read back into the tables above. `runtimeBudgetExceededReason` puts this figure, and the cell it
 * was read from, on every stop, so an operator can see at a glance whether the budget that killed
 * their cell has anything behind it that resembles the cell.
 */
export function laneWitnessesByBackend(lane) {
  const witnesses = lane === "video"
    ? VIDEO_RENDER_WITNESSES_SECONDS.map((witness) => ({ ...witness, seconds: witness.perRenderSeconds }))
    : IMAGE_CAPTURE_WITNESSES_SECONDS.map((witness) => ({ ...witness, seconds: witness.cycleSeconds }));
  const longest = new Map();
  for (const witness of witnesses) {
    if (!witness.completed) continue;
    const { backend } = anchorParts(witness.cell);
    const held = longest.get(backend);
    if (!held || witness.seconds > held.seconds) longest.set(backend, { cell: witness.cell, seconds: witness.seconds });
  }
  return new Map([...longest.entries()].sort(([left], [right]) => left.localeCompare(right)));
}
/** The packed-tier per-render LOWER BOUND the video budget must clear by the margin policy too. */
export const VIDEO_RENDER_LOWER_BOUND_SECONDS = 5_400;
/** The margin every lane default clears its witness by (see the basis above). */
export const PROBE_BUDGET_MARGIN = 1.8;
export const PROBE_BUDGET_MINUTES = { video: 165, image: 60 };

/** The lane a plan row is budgeted under: a video anchor renders more than one frame. */
export function probeLane(row) {
  return row.videoLane ? "video" : "image";
}

/**
 * This row's wall-clock budget in minutes: the runner's `--probe-budget-minutes`, else its lane's.
 *
 * The override is PER LANE (sc-22738 review). A bare `--probe-budget-minutes 240` still sets both,
 * because that is what it always meant; `video=240` raises the video lane and leaves the image
 * lane's tighter backstop where it is. Raising one lane by loosening both is how a knob meant to
 * rescue one wedged 14B video cell would have given every image cell four hours to hang in.
 */
export function probeBudgetMinutes(row, override = null) {
  const lane = probeLane(row);
  const minutes = override !== null && typeof override === "object" ? override[lane] : override;
  if (minutes !== null && minutes !== undefined) {
    if (!Number.isFinite(minutes) || minutes <= 0) fail("--probe-budget-minutes must be a positive number of minutes");
    return minutes;
  }
  return PROBE_BUDGET_MINUTES[lane];
}

/**
 * How far BEHIND the guard the runner's own backstop sits on a guarded capture (sc-22738).
 *
 * On Darwin the guard owns the stop path and must keep owning it: it alone can tell a wall-clock
 * stop from a footprint stop, and only a footprint stop states a bound. The runner's backstop is
 * therefore parked behind the guard's own deadline by more than the guard's whole escalation
 * (`--term-grace 1` plus its post-stop census), so it can only ever fire when the guard FAILED to
 * stop the group — the one case that used to have no bound at all.
 */
export const RUNNER_BACKSTOP_GRACE_SECONDS = 120;

/**
 * The wall-clock bound the RUNNER puts on one capture's process tree, in ms (sc-22738,
 * run 34356681566).
 *
 * THE DEFECT THIS CLOSES. The budget above only ever reached a probe through `watchdogGuard`, and
 * `guardsCapture` is `platform === "darwin"` — the footprint sampler is `/usr/bin/footprint`. So on
 * the Windows CUDA lane the capture was spawned with no bound of any kind: run 34356681566 sat on
 * `scail2_14b:bf16:candle` (85/132) from 15:15:45Z to the job's cancellation at 10:59:16Z the next
 * day — 19h43m against a 165-minute budget, 7.2x — and the remaining 47 cells were never reached.
 * Nothing was wrong with the budget; nothing was passing it.
 *
 * So the runner now bounds the capture itself, on every platform:
 *
 *   * UNGUARDED (win32, linux): exactly the budget. The runner IS the stop path.
 *   * GUARDED (darwin): the budget plus `RUNNER_BACKSTOP_GRACE_SECONDS`, so the guard always wins
 *     and the runner only fires when the guard did not.
 */
export function probeTimeoutMs(budgetMinutes, guarded) {
  if (!Number.isFinite(budgetMinutes) || budgetMinutes <= 0) fail("probeTimeoutMs needs a positive budgetMinutes");
  return Math.ceil((budgetMinutes * 60 + (guarded ? RUNNER_BACKSTOP_GRACE_SECONDS : 0)) * 1000);
}

/**
 * The `runtime_budget_exceeded` reason a wall-clock stop reports (sc-22738).
 *
 * Names the budget, the peak sampled (so a probe wedged at the ceiling reads differently from one
 * wedged at 3 GB), and the longest COMPLETED capture this lane has on record — and, when the run
 * was launched with `--probe-budget-minutes` below its lane's default, says in as many words that
 * the stop is a budget shortfall rather than evidence of a stall. The three `scail2_14b` cells of
 * the 90-minute campaign of 2026-09-07 were read as a hung engine for want of this sentence.
 *
 * Pure: `peak` is `watchdogPeakFootprint`'s reading or `null`, `ceiling` the guard's kill line as
 * a phrase — or `null` on a platform the guard does not run on, where saying "against the guard's
 * ceiling" would name a ceiling nothing enforced. `stoppedBy` is `"guard"` when the footprint guard
 * ended the probe on its own stop path and `"runner"` when the runner's backstop did
 * (`probeTimeoutMs`); the two are read differently, because a runner stop also means the guard was
 * absent or failed.
 *
 * SELF-CONSISTENT SECONDS (sc-22738 review). The `(…s)` beside the budget is DERIVED from
 * `budgetMinutes` and can no longer be handed a different quantity: the guarded runner arm used to
 * pass `error.timeoutMs`, its own deadline, and rendered "the 165-minute probe budget (10020s)" —
 * 165 minutes is 9,900 s. `stoppedAtSeconds` is that other deadline, the one that actually fired,
 * and it is named as ITSELF rather than as the budget.
 *
 * WHAT MAKES IT ACTIONABLE (sc-22738 review). A budget is a kill line, so every stop names the
 * longest completed capture on the stopped cell's OWN backend and the cell that figure was read
 * from — enough to see that the candle video figure is an `ltx_2_5` capture and this cell is a 14B
 * DiT — plus the per-lane flag that raises the budget. Otherwise a re-run is just the same kill at
 * the same second, which is what "permanently unmeasurable at the default budget" means.
 */
export function runtimeBudgetExceededReason({
  row, budgetMinutes, peak, ceiling, stoppedBy = "guard", stoppedAtSeconds = null,
}) {
  const lane = probeLane(row);
  const laneDefault = PROBE_BUDGET_MINUTES[lane];
  const witnessed = WITNESSED_CAPTURE_SECONDS[lane];
  const unit = lane === "video" ? "render" : "capture";
  const { backend } = anchorParts(row.key);
  const budgetElapsed = Math.round(budgetMinutes * 60);
  const footprint = ceiling === null || ceiling === undefined
    ? "peak physical footprint not sampled: the footprint guard is Darwin-only, so nothing sampled this probe"
    : `peak physical footprint ${peak ? `${peak.peakBytes} bytes over ${peak.samples} sample(s)` : "not sampled"} against the ${ceiling}`;
  // The deadline that fired, when it is not the budget itself: the runner's backstop sits
  // `RUNNER_BACKSTOP_GRACE_SECONDS` behind the guard on a guarded lane, and saying so is the whole
  // difference between "the guard was absent" and "the guard was there and failed to stop it".
  const fired = stoppedAtSeconds === null || stoppedAtSeconds === undefined ? budgetElapsed : Math.round(stoppedAtSeconds);
  let stop = "";
  if (stoppedBy === "runner") {
    stop = fired > budgetElapsed
      ? `The runner's own wall-clock backstop stopped the probe's process tree at ${fired}s, `
        + `${fired - budgetElapsed}s past the guard's own deadline: the guard did not stop the group. `
      : "The runner's own wall-clock backstop stopped the probe's process tree at that budget. ";
  } else if (fired !== budgetElapsed) {
    // The guard's `--max-runtime-seconds` is this same budget, so the two agreeing is the norm and
    // a disagreement is a defect worth reading on the row rather than swallowing.
    stop = `The guard's own stop fired at ${fired}s, not at the ${budgetElapsed}s it was given. `;
  }
  // sc-22738: the lane figure is PER RENDER on video (a video capture is one render) and a whole
  // capture cycle on image. sc-22738 review: and THIS BACKEND's own longest completed capture is
  // named beside it, with the cell it was read from — the candle video witnesses are all `ltx_2_5`,
  // and reading 446 s as evidence about `scail2_14b:bf16:candle`, a 14B DiT under CFG, is exactly
  // the extrapolation an operator must not make silently. The row states the figure, whose cell it
  // belongs to, and the flag; it claims NOTHING about what else has or has not completed, because
  // this table holds each backend's LONGEST capture rather than a record of every one.
  const own = laneWitnessesByBackend(lane).get(backend) ?? null;
  const witness = own === null ? "" : ` (longest on ${backend}: ${own.seconds}s, ${own.cell})`;
  let reason =
    `runtime_budget_exceeded: the ${budgetMinutes}-minute probe budget (${budgetElapsed}s) elapsed; `
    + `${footprint}. `
    + stop
    + `Nothing was measured, so no bound was recorded and this cell stays runnable. `
    + `The longest completed ${lane} ${unit} on record ran ${witnessed}s`
    + witness;
  if (budgetMinutes < laneDefault) {
    reason += `, and this run was launched with --probe-budget-minutes ${budgetMinutes}, below the ${lane} `
      + `lane's ${laneDefault}-minute default: this stop is a budget shortfall, not evidence of a stall. `
      + `Re-run it at the default budget or larger before reading anything into the flat footprint`;
  } else {
    // sc-22738 review: EVERY stop at or above the lane default poses the same question — a wedge,
    // or a budget this cell cannot finish inside? — and an operator who cannot raise the budget can
    // only re-run into the identical kill at the identical second. So the knob is named on the row,
    // in the exact spelling that raises THIS lane alone, whatever the witnesses say.
    reason += `. A re-run at this budget would stop at the same second: if the render was still `
      + `making progress, re-run the cell with --probe-budget-minutes ${lane}=${Math.round(budgetMinutes * 2)} `
      + `(the campaign's probe_budget_minutes input), which raises the ${lane} lane alone`;
  }
  return `${reason}.`;
}

export function watchdogCeilings({ memoryBytes }) {
  const bounds = [LTX_Q4_F305_CRASH_FOOTPRINT_BYTES - UNIFIED_RESERVE_BYTES, memoryBytes - UNIFIED_RESERVE_BYTES];
  return { maxFootprintBytes: Math.min(...bounds), minMemoryFreeBytes: UNIFIED_RESERVE_BYTES };
}

/**
 * The footprint hard stop every Darwin capture runs under: `scripts/memory-calibration-watchdog.py`
 * wrapped around the harness, the same guard `scripts/run-ltx-safety-canary.mjs` puts around its
 * contained runs, minus the nonce-authenticated child attestation and provider-phase channel that
 * only the frozen canary profiles speak — but WITH the completion handshake, so the capture exits
 * only after the guard's final sample (sc-26246). Without those the guard still does the one thing the
 * SC-18946 incident needed: it samples the guarded group's kernel `phys_footprint` every quarter
 * second and terminates the whole group the instant it reaches the ceiling, before the host
 * watchdog can panic.
 *
 * Both ceilings are DERIVED (`watchdogCeilings`) from the adapter's probed host memory and the
 * incident, never chosen here; the probe's wired limit is validated but is not a kill line.
 *
 * A WALL-CLOCK ceiling too, since sc-22738 (2026-09-07): `budgetMinutes` — see
 * `PROBE_BUDGET_MINUTES` for the figures and their basis. It is a REQUIRED argument, not a default
 * here, so no caller can spawn an unbounded probe by omission; the guard treats it as one more
 * trigger on its ONE stop path, so a runtime stop escalates and discriminates exactly as a
 * footprint stop does. What differs is what the RUNNER makes of it: a footprint stop measured a
 * lower bound, a runtime stop measured nothing at all.
 *
 * Darwin-only by construction — the footprint sampler is `/usr/bin/footprint`.
 */
export function watchdogGuard({ hardware, eventFile, budgetMinutes }) {
  const { memoryBytes, wiredLimitBytes } = hardware;
  if (!Number.isSafeInteger(memoryBytes) || memoryBytes <= 0) fail("watchdog guard needs a positive hardware.memoryBytes");
  if (wiredLimitBytes !== undefined) {
    if (!Number.isSafeInteger(wiredLimitBytes) || wiredLimitBytes <= 0) fail("watchdog guard needs a positive hardware.wiredLimitBytes");
    if (wiredLimitBytes > memoryBytes) fail("watchdog guard: wired ceiling above host memory");
  }
  if (!Number.isFinite(budgetMinutes) || budgetMinutes <= 0) fail("watchdog guard needs a positive budgetMinutes");
  const { maxFootprintBytes, minMemoryFreeBytes } = watchdogCeilings({ memoryBytes });
  if (maxFootprintBytes <= 0) fail(`watchdog guard: no positive footprint ceiling on a ${memoryBytes}-byte host`);
  return [
    // This runner's own tool, resolved against ITS checkout: the guard is not an artifact of the
    // tree being measured.
    path.join(ROOT, WATCHDOG),
    "--max-footprint-bytes", String(maxFootprintBytes),
    "--host-memory-bytes", String(memoryBytes),
    "--min-memory-free-bytes", String(minMemoryFreeBytes),
    // Minutes in, seconds out: the guard speaks seconds, the operator books minutes.
    "--max-runtime-seconds", String(budgetMinutes * 60),
    "--sample-interval", "2",
    "--telemetry-timeout", "10",
    "--term-grace", "1",
    "--event-file", eventFile,
    // sc-26246: without it, a capture whose root exited between the guard's census and its
    // footprint sample was a `RootTelemetryLost` hard stop, and a finished render was discarded as
    // `capture_failed`. The harness now asks for a final sample and exits only once it is
    // committed, so the guard never has to excuse a missing root.
    "--require-completion-handshake",
  ];
}

/**
 * The guard's `hard_stop` reason from its event log, or `null` when the log carries none (the
 * capture failed for a reason of its own, or never ran under the guard). A missing log is `null`,
 * never a throw: it is read on the failure path, where the ORIGINAL error must still surface.
 */
export async function watchdogHardStop(eventFile) {
  let body;
  try {
    body = await readFile(eventFile, "utf8");
  } catch (error) {
    if (error.code === "ENOENT") return null;
    throw error;
  }
  for (const line of body.split("\n")) {
    if (!line.trim()) continue;
    const event = JSON.parse(line);
    if (event.event === "hard_stop") return `watchdog hard stop: ${event.reason}`;
  }
  return null;
}

/**
 * The guard's own spelling of a WALL-CLOCK stop, as `watchdogHardStop` returns it (sc-22738).
 *
 * `memory-calibration-watchdog.py` writes `runtime_at_or_above_<seconds>s` — the argparse value is
 * a float, so `9000.0` and `3` both occur — for every path that ends on the runtime deadline: the
 * startup window, the sampling loop, and a telemetry probe bounded by the deadline. A test in
 * `memory-calibration-watchdog.test.mjs` binds that spelling to this pattern, because the two
 * scripts agree on it by string and nothing else would notice it drifting.
 */
export const RUNTIME_BUDGET_STOP_PATTERN = /^watchdog hard stop: runtime_at_or_above_(\d+(?:\.\d+)?)s$/;

/** The budget a runtime stop names, in seconds, or `null` when `hardStop` is not a runtime stop. */
export function runtimeBudgetStopSeconds(hardStop) {
  const match = RUNTIME_BUDGET_STOP_PATTERN.exec(String(hardStop ?? ""));
  return match ? Number(match[1]) : null;
}

/**
 * The guard's spelling of the one hard stop that MEASURED something (sc-22738 review).
 *
 * `memory-calibration-watchdog.py` writes `physical_footprint_at_or_above_<ceiling>:observed_<n>`
 * when the sampled footprint reaches the kill line, and the harness's own `parseWatchdogHardStop`
 * accepts exactly that spelling and refuses every other reason for the same reason: only a
 * footprint stop states a lower bound on the render's peak. This predicate is the runner's copy of
 * that rule, and a test drives the harness's parser with both a matching and a non-matching reason
 * so the two cannot drift apart silently.
 *
 * It exists because the runner's stopped-probe path has to tell "the guard measured a bound and
 * then the reap wedged" from every other way an event log can carry a `hard_stop` — including
 * `monitor_signal_SIGTERM`, which the guard writes in response to the runner's OWN kill.
 */
export const FOOTPRINT_BOUND_STOP_PATTERN =
  /^watchdog hard stop: physical_footprint_at_or_above_\d+:observed_\d+$/;

/** Whether this `watchdogHardStop` reading is a footprint stop, i.e. a measured lower bound. */
export function measuredFootprintBound(hardStop) {
  return FOOTPRINT_BOUND_STOP_PATTERN.test(String(hardStop ?? ""));
}

/**
 * The highest `phys_footprint` the guard sampled, `{ peakBytes, samples }`, or `null` when the log
 * states none (sc-22738).
 *
 * Read on the FAILURE path, where the original outcome must still surface, so — unlike the
 * harness's `parseWatchdogPeak`, whose caller is about to write a bound out of it — nothing here
 * throws: a missing, truncated or sample-less log yields `null` and the row says "not sampled".
 * This figure states no bound and is never recorded; it exists so the `--- key: status (reason)`
 * line tells a human how close the wedged probe was to the ceiling.
 */
export async function watchdogPeakFootprint(eventFile) {
  let body;
  try {
    body = await readFile(eventFile, "utf8");
  } catch {
    return null;
  }
  let peakBytes = null;
  let samples = 0;
  for (const line of body.split("\n")) {
    if (!line.trim()) continue;
    let event;
    try { event = JSON.parse(line); } catch { continue; }
    if (event?.event !== "sample") continue;
    const footprint = event.physicalFootprintBytes;
    if (!Number.isSafeInteger(footprint) || footprint <= 0) continue;
    samples += 1;
    if (peakBytes === null || footprint > peakBytes) peakBytes = footprint;
  }
  return peakBytes === null ? null : { peakBytes, samples };
}

/**
 * How a process-scoped Metal refusal is named on a row and in a commit subject (sc-22738). The
 * machine-readable spelling lives on the bound itself (`metal_submissions_ignored:observed_…`); this
 * is the human one, and it is a constant so the outcome table in the runbook has something to match.
 */
export const METAL_REFUSAL = "Metal refused this process's submissions at the host's wired limit";

/**
 * The PRODUCTION loader's own refusal of the PINNED artifact, as the adapter prints it (sc-22738).
 *
 * Every capture arm wraps `catalog.media().load(provider, &spec)` — the same call the worker makes
 * through `inference_runtime.rs` — as `load real <provider> <tier> provider: <engine error>`. When
 * that error is an `unsupported:`, the pinned engine has REFUSED THE SHIPPED ARTIFACT: nothing about
 * the walk, the host's memory, the plan or the adapter is implicated, and re-running changes
 * nothing until the rehost or the engine changes. Measured on 2026-09-06:
 *
 *   * `wan_2_2_i2v_14b:q4:mlx` — `… /q4/high_noise_model.safetensors packed head.head lacks scales`
 *   * `wan_2_2:{bf16,q4,q8}:mlx` — `wan2_2_ti2v_5b: config.json is not the complete canonical dense
 *     Wan2.2 TI2V-5B configuration`
 *
 * Both read as an ordinary `capture_failed` until now, which is the wrong claim twice over: it says
 * the WALK failed (exit 2, a red campaign) when the walk did exactly what it should, and it buries
 * the loader's own sentence — the only thing that tells the artifact owner what to fix — in a
 * generic bucket beside genuine harness breakage.
 *
 * Deliberately NOT a memory fact. An `exceeded` bound says "this cell's peak is at least N"; this
 * says "this cell does not load at all at this pin", so no evidence is recorded, no commit is made,
 * and the store is untouched. The anchor row simply reports what the engine said.
 */
export const ARTIFACT_UNSUPPORTED = "the pinned engine's production loader refused the shipped artifact";

/**
 * Matches the adapter's load-refusal line, capturing the engine's own reason.
 *
 * Anchored on the arms' shared wrapper — `load real <provider> <tier> provider:` — and on
 * `unsupported:`, gen-core's `Error::Unsupported` display. A load that fails any OTHER way (an I/O
 * error, a panic, a `Msg`) is NOT this: it stays `capture_failed`, because only `Unsupported` is the
 * engine declining a surface it understands rather than something going wrong.
 */
export const ARTIFACT_UNSUPPORTED_PATTERN =
  /^load real (\S+) (\S+) provider: unsupported: (.+)$/;

/**
 * The engine's exact reason if this stderr carries a production-loader artifact refusal, else null.
 *
 * Same shape as `metalSubmissionsIgnored`: a pure predicate over the child's captured stderr, one
 * spelling, no re-derivation at the call site. It reads every line rather than only the last,
 * because adapters print informational lines after the failure (the sc-22414 coherence tally) and
 * `failureReason` already had to be taught the same lesson.
 */
export function artifactUnsupported(stderr) {
  for (const line of String(stderr ?? "").split("\n")) {
    const match = ARTIFACT_UNSUPPORTED_PATTERN.exec(line.trim());
    if (match) return { provider: match[1], tier: match[2], reason: match[3] };
  }
  return null;
}

/**
 * Whether a capture of this anchor runs under the footprint guard: EVERY capture on Darwin. A
 * candle capture running on a Mac draws from the same unified pool the sampler measures, so the
 * host-RAM hazard is the same whichever adapter is under the harness (sc-22738 review); the guard
 * exists on no other platform.
 */
export function guardsCapture(key, platform = process.platform) {
  anchorParts(key);
  return platform === "darwin";
}

// ---------------------------------------------------------------------------------------------
// One anchor, end to end
// ---------------------------------------------------------------------------------------------

/**
 * The extractor carries each anchor's currency key forward from the store and FAILS for an anchor
 * id it has never seen — by design, so a new anchor can never borrow the pin's digest. A fresh
 * capture is exactly that case (record ids are content-derived, so the anchor id is new). Seed the
 * new id with a placeholder key so the store can be regenerated, then let `--stamp-anchors`, which
 * runs next and rewrites every key at its record's own revision, replace it before the commit.
 */
export const NEW_ANCHOR_PATTERN = /anchor (\S+) has no recorded loader-closure digest/;

export async function extractSeedingNewAnchors(exec, root, log, limit = 8) {
  for (let attempt = 0; ; attempt += 1) {
    try {
      await exec(process.execPath, ["scripts/extract-memory-anchors.mjs"], { log });
      return;
    } catch (error) {
      const match = NEW_ANCHOR_PATTERN.exec(String(error.stderr ?? error.message ?? ""));
      if (!match || attempt >= limit) throw error;
      const storePath = path.join(root, ANCHOR_STORE_PATH);
      const store = JSON.parse(await readFile(storePath, "utf8"));
      // sc-22738: a measured lower bound is seeded into ITS OWN array. The extractor reads the
      // currency key out of whichever array the row lives in, so seeding a bound among the anchors
      // would leave the extractor still refusing it on the next attempt and burn the retry budget.
      // SW-F363: and a regime anchor (`regime:`-prefixed id) into `regimeAnchors`, for the same reason.
      const rows = match[1].startsWith("exceeded:")
        ? (store.exceededBounds ??= [])
        : match[1].startsWith("regime:")
          ? (store.regimeAnchors ??= [])
          : store.anchors;
      if (rows.some((row) => row.id === match[1])) throw error;
      rows.push({ id: match[1], source: { loaderClosureDigest: SEED_DIGEST } });
      await writeFile(storePath, `${JSON.stringify(store, null, 2)}\n`);
      log?.write(`seeded new anchor ${match[1]} for extraction; --stamp-anchors derives its key next\n`);
    }
  }
}

/** Longest failure reason a summary row carries. The ONLY bound: never a delimiter, see below. */
export const FAILURE_REASON_LIMIT = 300;

// ---------------------------------------------------------------------------------------------
// A CONTAMINATED GPU IS A HOST CONDITION, NOT A CATALOG OF PER-CELL FAILURES (sc-22738)
// ---------------------------------------------------------------------------------------------
//
// CUDA run 34272596969: pid 6308 — an orphaned `memory-candle-adapter.exe` left behind when the
// PREVIOUS dispatch (34271044903) was cancelled; the runner's own "Cleaning up orphan processes"
// does not reach a detached grandchild — was resident on GPU 1 from the very first cell. The
// engine's stable-idle guard did its job and refused every peak as contaminated, so the walk spent
// FIFTY-ONE guarded renders, roughly an hour of GPU time, producing fifty-one copies of one fact
// about the host.
//
// Two separate fixes, in two places, because these are two different problems:
//
//   * `.github/workflows/memory-catalog-campaign.yml` → `scripts/ci/memory-catalog/gpu-preflight.sh`
//     stops the walk from STARTING on a dirty GPU, and reaps our own orphans first.
//   * this file stops a walk that has ALREADY started once the host proves it is contaminated.
//
// The guard itself is untouched: it is measurement validity — a peak sampled beside a foreign
// process is not this model's peak — not a gate on anything shipping.
//
// This abort is deliberately NOT the shape of the empty-snapshot fix above. A host condition that
// invalidates EVERY remaining cell is worth stopping for; a per-cell condition never is.

/** How many consecutive contaminated captures naming the SAME process prove a contaminated HOST. */
export const CONTAMINATION_ABORT_STREAK = 5;

const CONTAMINATION_PIDS_RE = /pure compute processes \[([\d,\s]*)\]/;

/** The pids an "untrustworthy stable idle baseline" reason names, or `null` for any other reason. */
export function contaminationPids(reason) {
  const match = CONTAMINATION_PIDS_RE.exec(String(reason ?? ""));
  if (!match) return null;
  const pids = match[1].split(",").map((pid) => pid.trim()).filter(Boolean).map(Number);
  return pids.length > 0 && pids.every(Number.isInteger) ? pids : null;
}

/**
 * The compute processes `nvidia-smi` reports on the profiled GPU, as `pid → "<name> (<memory>)"`.
 *
 * Queried by the RUNNER rather than named by the engine on purpose: the guard's message is
 * `candle-gen`'s, at the pinned inference revision, and a bare pid there is useless to whoever has
 * to go and kill it. An unavailable or unparsable `nvidia-smi` yields an empty map — the reason
 * then reads exactly as it does today, with the pid alone.
 */
export async function gpuComputeProcesses({ runCommand = run, env = process.env } = {}) {
  const byPid = new Map();
  const device = env.CUDA_VISIBLE_DEVICES;
  const argv = ["--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"];
  if (device) argv.unshift("-i", device);
  let stdout;
  try {
    ({ stdout } = await runCommand("nvidia-smi", argv, { env }));
  } catch {
    return byPid;
  }
  for (const line of String(stdout).split("\n")) {
    const [pid, name, memory] = line.split(",").map((field) => field.trim());
    if (!/^\d+$/.test(pid ?? "")) continue;
    byPid.set(Number(pid), memory ? `${name} (${memory})` : name);
  }
  return byPid;
}

/** `reason` with every pid it names annotated with that process's name, where one is known. */
export function nameContaminatingProcesses(reason, pids, byPid) {
  const named = pids.filter((pid) => byPid.has(pid));
  if (named.length === 0) return reason;
  const describe = named.map((pid) => `${pid} = ${byPid.get(pid)}`).join("; ");
  return `${reason} [${describe}]`;
}

/** The walk-level halt a contaminated host earns once the streak is proven. */
export function contaminatedHostHalt(pids, byPid, streak = CONTAMINATION_ABORT_STREAK) {
  const described = pids
    .map((pid) => (byPid.has(pid) ? `${pid} (${byPid.get(pid)})` : String(pid)))
    .join(", ");
  return (
    `${streak} consecutive captures were refused for the SAME foreign compute process on the `
    + `profiled GPU: ${described}. That is a contaminated HOST, not ${streak} model failures — `
    + "every remaining anchor would be refused the same way and burn a guarded render doing it. "
    + "Kill the process (a leftover memory-*-adapter from a cancelled run is the usual cause; the "
    + "runner's orphan cleanup does not reach a detached grandchild), then re-run the walk. No "
    + "measurement was recorded for any of the refused cells."
  );
}

/**
 * A line the adapter wrote as INFORMATION rather than as its outcome.
 *
 * The adapter's `protocol` module documents exactly one such prefix: `flush_deferred_notes` emits
 * every deferred note as `memory-strategy provider adapter: note: <text>`, and `protocol::fail`
 * calls it AFTER writing the failure line, so on a failed capture the note lines are the LAST
 * things on stderr. The banner is optional here because a note can also reach the runner already
 * unwrapped, and the whole prefix is anchored so a real failure message that merely CONTAINS the
 * word "note" is never skipped.
 */
export const INFORMATIONAL_LINE_PATTERN =
  /^(?:memory-strategy provider adapter: )?note:/;

/**
 * The LAST line of a child's stderr that names the failure, not the Node banner after it.
 *
 * sc-22738: this used to take the FIRST line matching `/^(Error|…Error|fatal|error)\b/`, falling
 * back to the first non-banner line. Both arms read the wrong end of the message. The harness
 * rejects a failed provider with `${command} exited ${code}: ${stderr.trim()}` — the adapter's WHOLE
 * stderr, many lines, terminal error last — and adapters print informational lines before it. Every
 * Mage anchor in the 09-06 campaign therefore reported `capture_failed` with
 * `GPU-view coherence retries during this render: mlx_gen=0 mlx_llm=0 (sc-22414)`, the sc-22414
 * coherence tally the adapter prints on the way out, while the actual refusal —
 * `a synchronized Mage-Flow lifecycle phase reported a zero active peak` — sat on the next line and
 * reached no summary row. Reading from the END gets the adapter's terminal error under both
 * shapes, because Node's own frames and version banner are the only thing that follows it.
 *
 * The full stderr is unchanged and still in the anchor log; this only picks what the one-line
 * summary quotes. It is bounded by LENGTH alone — never truncated at a `;` or a `)`, because both
 * occur inside real adapter messages (`mlx_gen=0 mlx_llm=0 (sc-22414)`) and cutting there loses the
 * half that names the cell.
 */
export function failureReason(error) {
  const stderr = String(error.stderr ?? "");
  // No child stderr means the runner itself refused (`fail`), and those messages are ONE statement
  // that may wrap — "post-steps changed paths this run does not own:" and then the paths. Keeping
  // only the last line would drop the sentence and quote a bare path, so join instead.
  if (!stderr.trim()) {
    return String(error.message ?? "unknown failure")
      .split("\n").map((line) => line.trim()).filter(Boolean)
      .join(" ").slice(0, FAILURE_REASON_LIMIT) || "unknown failure";
  }
  // SW-F363 (campaign run 43794810762): Node prints a thrown error's own properties AFTER its stack
  // as an object literal whose opening brace ends the LAST STACK FRAME (`    at fn (file) {`), then
  // `  errno: -28,` … `}` — nested `[cause]:` errors, `details: { … }` and arrays included. Four
  // `ingest_failed` rows quoted the bare `}`. So the literal is stripped from the RAW lines first —
  // before frames are filtered, or its opening brace would be filtered with them and the depth count
  // would never close — and when one was stripped, the reason is the error's own header line plus
  // any continuation of its message (an AssertionError's `1 !== 2`), not whatever came last.
  const raw = stderr
    .split("\n")
    .map((line) => line.trim())
    .filter((line) => line && !/^Node\.js v/.test(line));
  const stripped = withoutTrailingLiteral(raw);
  const lines = stripped.filter((line) => !/^at /.test(line) && !/^\.\.\. \d+ lines? matching /.test(line));
  // sc-22738, the SECOND half of the same defect. Reading from the end fixed the ordering, and
  // then `protocol::fail` was taught to defer its informational notes until AFTER the failure
  // line — so the last line became the sc-22414 coherence tally again, this time by construction.
  // Informational lines are not outcomes: skip them and quote the last line that is one. Falling
  // back to the last line overall keeps a stderr that is ONLY notes from reporting nothing.
  const outcome = lines.filter((line) => !INFORMATIONAL_LINE_PATTERN.test(line));
  if (stripped.length !== raw.length) {
    const header = outcome.findLastIndex((line) => /^(?:[A-Z][A-Za-z]*)?Error\b/.test(line));
    if (header !== -1) return outcome.slice(header).join(" ").slice(0, FAILURE_REASON_LIMIT);
  }
  return ((outcome.at(-1) ?? lines.at(-1) ?? raw.at(-1)) ?? "unknown failure").slice(0, FAILURE_REASON_LIMIT);
}

/**
 * `lines` minus a trailing object/array literal (see `failureReason`), balanced from its closing
 * line back to the line whose trailing `{`/`[` opens it; that line's other text is kept. Unchanged
 * when the last line does not close a literal, or the literal never balances.
 */
export function withoutTrailingLiteral(lines) {
  if (lines.length === 0 || !/^[\]})]+[,;]?$/.test(lines.at(-1))) return lines;
  let depth = 0;
  for (let index = lines.length - 1; index >= 0; index -= 1) {
    const line = lines[index];
    depth += (line.match(/[\]}]/g) ?? []).length - (line.match(/[[{]/g) ?? []).length;
    if (depth <= 0) {
      const opener = line.replace(/[[{]\s*$/, "").trim();
      return opener ? [...lines.slice(0, index), opener] : lines.slice(0, index);
    }
  }
  return lines;
}

/** How many trailing stderr lines of a failed ingest the walk prints into the step log. */
export const INGEST_STDERR_TAIL_LINES = 60;

/**
 * The last `limit` lines of a failed child's stderr (or its message when it had none), for the
 * job's step log. SW-F363: the per-anchor log lives in the work dir — an artifact — and the
 * one-line summary row cannot hold a multi-line error, so without this the CI log carried nothing
 * but the summary for four `ingest_failed` rows.
 */
export function stderrTail(error, limit = INGEST_STDERR_TAIL_LINES) {
  const text = String(error?.stderr ?? "").trim() || String(error?.message ?? "unknown failure");
  return text.split("\n").slice(-limit).join("\n");
}

/**
 * Owner rule (no job requires an idle GPU): a Candle CUDA capture may share its card with a resident
 * co-tenant -- the desktop app holding a loaded model, say. The engine's in-process probe measures
 * peak - stable baseline, which is this capture's own footprint only while the co-tenant stays
 * put. So the walker brackets every capture: a baseline window of the card BEFORE the adapter starts
 * and another AFTER it exits (neither includes our process). If the co-tenant moved in between, the
 * peak may hold someone else's allocation: the attempt is discarded and retried, and after
 * `CO_TENANT_ATTEMPTS` moved attempts the cell is refused rather than committed with a bad number.
 */
export const CO_TENANT_WINDOW = Object.freeze({ samples: 5, intervalMs: 200 });
export const CO_TENANT_MAX_SHIFT_MIB = 256;
export const CO_TENANT_ATTEMPTS = 3;
/** WDDM can keep charging an exited process's memory for a few seconds (MOSS allows 30 s). */
export const CO_TENANT_SETTLE_MS = 30_000;
const NVIDIA_SMI_TIMEOUT_MS = 30_000;

/**
 * The physical GPU a Candle capture renders on, or `null` when the walker cannot bracket it. Only a
 * PCI-bus-ordered single index names the same card to CUDA and to `nvidia-smi -i`.
 */
export function coTenantGpu(row, env) {
  if (anchorParts(row.key).backend !== "candle" || env.CUDA_DEVICE_ORDER !== "PCI_BUS_ID") return null;
  const device = String(env.CUDA_VISIBLE_DEVICES ?? "").trim();
  return /^\d+$/.test(device) ? device : null;
}

/**
 * One baseline window of the card's device-level `memory.used` (MiB), plus the pure-compute ("C")
 * processes `nvidia-smi pmon` reports on it -- a co-tenant that starts or exits across a capture is
 * named even when its memory happens to return to the same level.
 */
export async function sampleCardBaseline(gpu, { env = process.env, runCommand = run, sleep = (ms) => new Promise((done) => setTimeout(done, ms)) } = {}) {
  const samples = [];
  for (let index = 0; index < CO_TENANT_WINDOW.samples; index += 1) {
    if (index) await sleep(CO_TENANT_WINDOW.intervalMs);
    const { stdout } = await runCommand("nvidia-smi", ["-i", gpu, "--query-gpu=memory.used", "--format=csv,noheader,nounits"], { env, timeoutMs: NVIDIA_SMI_TIMEOUT_MS });
    const value = Number(String(stdout).trim());
    if (!Number.isInteger(value) || value < 0) throw new Error(`unreadable memory.used for GPU ${gpu}: ${String(stdout).trim()}`);
    samples.push(value);
  }
  const { stdout: pmon } = await runCommand("nvidia-smi", ["pmon", "-i", gpu, "-c", "1", "-s", "um"], { env, timeoutMs: NVIDIA_SMI_TIMEOUT_MS });
  const compute = String(pmon).split("\n").map((line) => line.trim().split(/\s+/))
    .filter((fields) => fields.length >= 3 && /^\d+$/.test(fields[1]) && fields[2] === "C").map((fields) => Number(fields[1]));
  return { samples, min: Math.min(...samples), max: Math.max(...samples), compute: [...new Set(compute)].sort((a, b) => a - b) };
}

/**
 * The after-capture window, re-taken until the exited adapter's memory has left the counter (its
 * min is back within the limit of the before window) or `CO_TENANT_SETTLE_MS` runs out.
 */
export async function settledCardBaseline(gpu, before, { sample = sampleCardBaseline, env, clock = Date.now, sleep = (ms) => new Promise((done) => setTimeout(done, ms)) } = {}) {
  const started = clock();
  for (;;) {
    const after = await sample(gpu, { env });
    if (after.min - before.min <= CO_TENANT_MAX_SHIFT_MIB || clock() - started >= CO_TENANT_SETTLE_MS) return after;
    await sleep(1_000);
  }
}

/** How often the walker reads per-process GPU activity while a Candle capture runs. */
export const CO_TENANT_POLL_MS = 2_000;
/** The adapter's own process as `nvidia-smi pmon` truncates its command name. */
const ADAPTER_COMMAND_PREFIX = "memory-cand";

/** Rows of `nvidia-smi pmon -s um`, columns located by the `# gpu pid type ...` header. */
export function parsePmon(text) {
  const lines = String(text).split("\n").map((line) => line.trim()).filter(Boolean);
  const header = lines.find((line) => /^#\s*gpu\b/.test(line));
  if (!header) return null;
  const columns = header.replace(/^#\s*/, "").split(/\s+/);
  const at = (name) => columns.indexOf(name);
  if (at("pid") < 0 || at("type") < 0 || at("sm") < 0 || at("mem") < 0) return null;
  return lines.filter((line) => !line.startsWith("#")).map((line) => line.split(/\s+/))
    .filter((fields) => /^\d+$/.test(fields[at("pid")] ?? ""))
    .map((fields) => ({
      pid: Number(fields[at("pid")]), type: fields[at("type")], sm: fields[at("sm")], mem: fields[at("mem")],
      ...(at("fb") >= 0 ? { fb: fields[at("fb")] } : {}),
      command: at("command") >= 0 ? fields.slice(at("command")).join(" ") : "",
    }));
}

/**
 * What a co-tenant is doing, from one pmon row. pmon prints `-` for a process it took no
 * utilization sample of -- an idle context -- so `-` is idle, NOT unreadable (SW-6138, owner rule:
 * "you don't need a completely pristine GPU, you just need it to fit"). A number above zero is
 * activity.
 */
export function coTenantIsActive(row) {
  const busy = (value) => /^\d+$/.test(String(value ?? "")) && Number(value) > 0;
  return busy(row.sm) || busy(row.mem);
}

/** A pmon `fb` (MiB) or apps `used_memory` reading as a number, or `null` where the driver has none. */
export function mibReading(value) {
  const match = /^(\d+)(?:\s*MiB)?$/.exec(String(value ?? "").trim());
  return match ? Number(match[1]) : null;
}

/**
 * Codex review (PR #3435): equal before/after windows cannot certify a capture -- a resident
 * co-tenant can allocate and free VRAM in the middle of it, and the device-wide peak then holds its
 * memory. So while the capture runs, every pure-compute ("C") process other than our adapter must be
 * one that was already resident, must not be computing, and must keep the memory it held at
 * admission (`residentFb`, MiB, where the driver reports one). An IDLE resident co-tenant -- the
 * desktop app holding a context, pmon `-` or 0 -- is recorded and admitted (SW-6138). A new compute
 * process, measurable activity, a co-tenant whose memory moves, or unreadable pmon output means the
 * peak cannot be attributed to the adapter: the attempt is discarded and retried. Graphics/C+G
 * desktop clients are not judged.
 */
export function coTenantActivity(rows, resident, residentFb = new Map(), limit = CO_TENANT_MAX_SHIFT_MIB) {
  if (rows === null) return ["nvidia-smi pmon output unreadable; the peak cannot be attributed to the adapter"];
  const reasons = [];
  for (const row of rows) {
    if (row.type !== "C" || row.command.startsWith(ADAPTER_COMMAND_PREFIX)) continue;
    if (!resident.includes(row.pid)) {
      reasons.push(`compute process ${row.pid} (${row.command || "unnamed"}) appeared during the capture`);
      continue;
    }
    if (coTenantIsActive(row)) {
      reasons.push(`co-tenant ${row.pid} (${row.command || "unnamed"}) was active during the capture (sm ${row.sm}%, mem ${row.mem}%)`);
    }
    const admitted = residentFb.get(row.pid);
    const now = mibReading(row.fb);
    if (admitted != null && now != null && Math.abs(now - admitted) > limit) {
      reasons.push(`co-tenant ${row.pid} (${row.command || "unnamed"}) memory moved ${admitted} -> ${now} MiB during the capture`);
    }
  }
  return reasons;
}

/** Poll per-process activity for the whole capture; `stop()` returns the distinct reasons seen. */
export function monitorCoTenants(gpu, resident, { env = process.env, runCommand = run, pollMs = CO_TENANT_POLL_MS, residentFb = new Map() } = {}) {
  const reasons = new Set();
  let running = true;
  let wake = null;
  const loop = (async () => {
    while (running) {
      try {
        const { stdout } = await runCommand("nvidia-smi", ["pmon", "-i", gpu, "-c", "1", "-s", "um"], { env, timeoutMs: NVIDIA_SMI_TIMEOUT_MS });
        for (const reason of coTenantActivity(parsePmon(stdout), resident, residentFb)) reasons.add(reason);
      } catch (error) {
        reasons.add(`nvidia-smi pmon failed during the capture: ${error.message}`);
      }
      if (!running) break;
      await new Promise((done) => { wake = done; setTimeout(done, pollMs); });
    }
  })();
  return { stop: async () => { running = false; wake?.(); await loop; return [...reasons]; } };
}

/** Why the co-tenant baseline moved across a capture, or `null` when it held. */
export function coTenantShift(before, after, limit = CO_TENANT_MAX_SHIFT_MIB) {
  const reasons = [];
  for (const [name, window] of [["before", before], ["after", after]]) {
    if (window.max - window.min > limit) reasons.push(`${name} window unstable (${window.min}-${window.max} MiB)`);
  }
  const shift = after.min - before.min;
  if (Math.abs(shift) > limit) reasons.push(`baseline moved ${shift > 0 ? "+" : ""}${shift} MiB (${before.min} -> ${after.min} MiB, allowed ${limit})`);
  const named = (list) => (list ?? []).join(",") || "none";
  if (named(before.compute) !== named(after.compute)) reasons.push(`pure-compute co-tenants changed (${named(before.compute)} -> ${named(after.compute)})`);
  return reasons.length ? reasons.join("; ") : null;
}

// ---------------------------------------------------------------------------------------------
// SW-6138: admission by FIT, not by an empty card
// ---------------------------------------------------------------------------------------------
//
// Owner rule (2026-11-28): "You don't need a completely pristine GPU, you just need it to fit."
// A Candle capture is admitted onto a shared card when the card's FREE memory covers the anchor's
// requirement plus the Candle lane's dedicated-VRAM reserve, and no co-tenant is computing. An idle
// co-tenant -- a compute context with no measurable SM/memory activity (pmon `-` or 0), such as the
// open desktop app -- never blocks; it is recorded in the capture evidence (`coTenantCensus`) so a
// measurement taken beside it is auditable. This is the same rule the CI lease applies
// (`scripts/ci/windows_cuda_execution.py` `shared_decision`, rule b8b59242). The during-capture
// bracket (`coTenantShift`, `coTenantActivity`) still discards an attempt in which a co-tenant
// computed, appeared, or moved its memory.

/**
 * The Candle lane's dedicated-VRAM allocator/context reserve in MiB:
 * `sceneworks_core::memory_anchor::DEDICATED_VRAM_ALLOCATOR_SLACK_GB` (2.0), read as GiB so the
 * reserve never rounds down. Bound to the Rust declaration by a test.
 */
export const CO_TENANT_RESERVE_MIB = 2048;
/**
 * With no requirement estimate for a cell, fit cannot be computed, so the card must be close to
 * empty: at most this much of it in use. Matches `observedOperatingConditions.foreignProcessLimitBytes`.
 */
export const CO_TENANT_UNKNOWN_REQUIREMENT_MAX_USED_MIB = 2048;
/** The same busy-device ceiling the CI lease uses (`SHARED_MAX_UTILIZATION_PERCENT`). */
export const CO_TENANT_MAX_UTILIZATION_PERCENT = 30;
/** How long a cell waits for an active co-tenant to go idle, or for memory to free, before refusing. */
export const CO_TENANT_ADMISSION_WAIT_MS = 15 * 60_000;
export const CO_TENANT_ADMISSION_POLL_MS = 30_000;

/**
 * One census of the card: its total/used/free memory and utilization, and every pure-compute
 * co-tenant with its pid, full name, memory and pmon activity. Graphics/C+G desktop contexts are
 * not co-tenants here (they hold no compute work); our own adapter is excluded by name.
 */
export async function cardCensus(gpu, { env = process.env, runCommand = run, clock = () => new Date() } = {}) {
  const { stdout: device } = await runCommand("nvidia-smi", ["-i", gpu, "--query-gpu=memory.total,memory.used,memory.free,utilization.gpu", "--format=csv,noheader,nounits"], { env, timeoutMs: NVIDIA_SMI_TIMEOUT_MS });
  const [totalMiB, usedMiB, freeMiB, utilizationPercent] = String(device).trim().split(",").map((field) => Number(field.trim()));
  if (![totalMiB, usedMiB, freeMiB].every(Number.isInteger) || totalMiB <= 0) {
    throw new Error(`unreadable memory census for GPU ${gpu}: ${String(device).trim()}`);
  }
  const { stdout: pmon } = await runCommand("nvidia-smi", ["pmon", "-i", gpu, "-c", "1", "-s", "um"], { env, timeoutMs: NVIDIA_SMI_TIMEOUT_MS });
  const rows = parsePmon(pmon);
  if (rows === null) throw new Error(`unreadable nvidia-smi pmon census for GPU ${gpu}`);
  const names = await gpuComputeProcesses({ runCommand, env: { ...env, CUDA_VISIBLE_DEVICES: gpu } });
  const appsMemory = new Map();
  try {
    const { stdout } = await runCommand("nvidia-smi", ["-i", gpu, "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"], { env, timeoutMs: NVIDIA_SMI_TIMEOUT_MS });
    for (const line of String(stdout).split("\n")) {
      const [pid, used] = line.split(",").map((field) => field.trim());
      if (/^\d+$/.test(pid ?? "")) appsMemory.set(Number(pid), mibReading(used));
    }
  } catch { /* per-process memory is optional evidence; the card's free memory decides fit */ }
  const coTenants = rows
    .filter((row) => row.type === "C" && !row.command.startsWith(ADAPTER_COMMAND_PREFIX))
    .map((row) => {
      const fbMiB = mibReading(row.fb);
      const named = names.get(row.pid);
      return {
        pid: row.pid,
        type: row.type,
        name: named ? named.replace(/ \([^)]*\)$/, "") : (row.command || "unnamed"),
        usedMiB: appsMemory.get(row.pid) ?? fbMiB,
        sm: row.sm,
        mem: row.mem,
        active: coTenantIsActive(row),
      };
    });
  return {
    observedAt: clock().toISOString(),
    gpu,
    totalMiB,
    usedMiB,
    freeMiB,
    utilizationPercent: Number.isFinite(utilizationPercent) ? utilizationPercent : null,
    coTenants,
    residentFb: new Map(rows.filter((row) => row.type === "C" && mibReading(row.fb) != null).map((row) => [row.pid, mibReading(row.fb)])),
  };
}

/**
 * What the cell needs on the card, in bytes, and where the figure comes from: the largest packaged
 * anchor envelope for this exact (model, tier, backend) cell -- a measurement at the plan's own
 * geometry -- else the manifest's measured per-tier VRAM, else its minimum memory. `null` when none
 * exists (a never-measured cell of a model with no published figure).
 */
export function captureRequirement(row, { store, models }) {
  const parts = anchorParts(row.key);
  const transformerVariant = row.transformerVariant ?? parts.transformerVariant ??
    (parts.modelId === "ltx_2_5" ? (parts.backend === "mlx" ? "dev" : "distilled") : null);
  const decoder = row.decoder ?? parts.decoder ?? (parts.modelId === "ltx_2_5" ? "conv" : null);
  const allAnchors = [...(store?.anchors ?? []), ...(store?.regimeAnchors ?? [])]
    .filter((anchor) => anchor.modelId === parts.modelId && anchor.tier === parts.tier && anchor.backend === parts.backend &&
      (!transformerVariant || (anchor.transformerVariant === transformerVariant && anchor.decoder === decoder)));
  const matchesRegime = (anchor, regime) => {
    if (!anchor.anchorRole && anchor.regime === regime) return true;
    if (regime === "optimized") return anchor.anchorRole === "optimized" || anchor.anchorRole === "resident_and_optimized";
    if (regime === "resident") return anchor.anchorRole === "resident" || anchor.anchorRole === "resident_and_optimized";
    return anchor.regime === regime;
  };
  const residentBase = row.strategy?.rung === "resident" ||
    (ENGINES_THAT_ALWAYS_STAGE[parts.backend]?.has(row.provider) && row.strategy?.rung === "staged_residency");
  const regime = parts.regime ?? (residentBase ? "resident" : null);
  const matching = regime
    ? allAnchors.filter((anchor) => matchesRegime(anchor, regime))
    : allAnchors.filter((anchor) => !anchor.regime && anchor.anchorRole !== "resident");
  // A second resident size has no anchor of its own until measured; its nearest measurement is the
  // cell's resident anchor (the same composition at a smaller size), not the cell's other regimes.
  const residentForLarge = parts.regime === "resident_large" && matching.length === 0
    ? allAnchors.filter((anchor) => matchesRegime(anchor, "resident"))
    : [];
  // Never block an `:optimized` capture with a much larger resident/interim envelope when no
  // optimized anchor has been measured yet; fall through to the manifest minimum instead.
  const anchors = matching.length > 0
    ? matching
    : residentForLarge.length > 0 ? residentForLarge : (regime === "optimized" ? [] : allAnchors);
  const envelope = Math.max(0, ...anchors.map((anchor) => anchor.overallAllocatorEnvelopeBytes ?? 0));
  // `remeasure`: the figure is this cell's own earlier measurement of the composition being
  // captured, so an implausible value must not block the capture that replaces it.
  const remeasure = matching.length > 0 || residentForLarge.length > 0;
  if (envelope > 0) return { bytes: envelope, source: `packaged ${row.key} anchor envelope`, remeasure };
  const lane = (models ?? []).find((entry) => entry.id === parts.modelId)?.[parts.backend];
  const tierGb = parts.regime === "optimized" ? null : lane?.vramGbByTier?.[parts.tier];
  if (Number.isFinite(tierGb) && tierGb > 0) return { bytes: Math.round(tierGb * 1e9), source: `manifest ${parts.backend}.vramGbByTier.${parts.tier}` };
  if (Number.isFinite(lane?.minMemoryGb) && lane.minMemoryGb > 0) return { bytes: Math.round(lane.minMemoryGb * 1e9), source: `manifest ${parts.backend}.minMemoryGb` };
  return { bytes: null, source: "no packaged anchor or manifest memory figure" };
}

/** The pure admission rule over one census: `{ admitted, reasons, requiredMiB }`. */
export function coTenantAdmission(census, requirement, { reserveMiB = CO_TENANT_RESERVE_MIB } = {}) {
  const reasons = [];
  for (const tenant of census.coTenants) {
    if (tenant.active) reasons.push(`co-tenant ${tenant.pid} (${tenant.name}) is computing (sm ${tenant.sm}%, mem ${tenant.mem}%)`);
  }
  if (census.utilizationPercent != null && census.utilizationPercent > CO_TENANT_MAX_UTILIZATION_PERCENT) {
    reasons.push(`card busy: utilization ${census.utilizationPercent}% > ${CO_TENANT_MAX_UTILIZATION_PERCENT}%`);
  }
  let requiredMiB = null;
  const estimateMiB = requirement?.bytes ? Math.ceil(requirement.bytes / 2 ** 20) + reserveMiB : null;
  // A cell's OWN earlier measurement that exceeds the whole card cannot be met by waiting for
  // co-tenants, and it is the very figure this capture replaces: fit is then unknown, so it is
  // admitted exactly as a cell with no estimate is, only on a near-empty card. Any other estimate
  // above the card still refuses (a cell that can never fit is not attempted).
  const unattainable = requirement?.remeasure === true && estimateMiB !== null && Number.isFinite(census.totalMiB) && estimateMiB > census.totalMiB;
  if (estimateMiB !== null && !unattainable) {
    requiredMiB = estimateMiB;
    if (census.freeMiB < requiredMiB) {
      reasons.push(`does not fit: free ${census.freeMiB} MiB < required ${requiredMiB} MiB (${requirement.source} + ${reserveMiB} MiB reserve)`);
    }
  } else if (census.usedMiB > CO_TENANT_UNKNOWN_REQUIREMENT_MAX_USED_MIB) {
    const why = unattainable
      ? `the ${estimateMiB} MiB estimate (${requirement.source} + ${reserveMiB} MiB reserve) exceeds the ${census.totalMiB} MiB card`
      : `no requirement estimate (${requirement?.source ?? "none"})`;
    reasons.push(`${why}, so the card must be near empty: ${census.usedMiB} MiB used > ${CO_TENANT_UNKNOWN_REQUIREMENT_MAX_USED_MIB} MiB`);
  }
  return { admitted: reasons.length === 0, reasons, requiredMiB };
}

/**
 * Census and decide until the card admits the cell or `waitMs` runs out. A wait prints when it
 * starts and on every poll, naming why, so an active co-tenant is never a silent stall.
 */
export async function admitCard(gpu, requirement, { census = cardCensus, env, clock = Date.now, sleep = (ms) => new Promise((done) => setTimeout(done, ms)), waitMs = CO_TENANT_ADMISSION_WAIT_MS, pollMs = CO_TENANT_ADMISSION_POLL_MS, say = (line) => process.stdout.write(`${line}\n`) } = {}) {
  const started = clock();
  for (;;) {
    const observed = await census(gpu, { env });
    const decision = coTenantAdmission(observed, requirement);
    if (decision.admitted) return { ...decision, census: observed };
    const waited = clock() - started;
    if (waited >= waitMs) return { ...decision, census: observed };
    say(`    waiting for GPU ${gpu} to admit the capture (${Math.round(waited / 1000)}s): ${decision.reasons.join("; ")}`);
    await sleep(pollMs);
  }
}

/** The census as it is recorded on every captured record (`coTenantCensus`, schema v1). */
export function coTenantCensusRecord(admission, requirement) {
  const { census } = admission;
  return {
    schemaVersion: 1,
    gpu: census.gpu,
    observedAt: census.observedAt,
    totalBytes: census.totalMiB * 2 ** 20,
    usedBytes: census.usedMiB * 2 ** 20,
    freeBytes: census.freeMiB * 2 ** 20,
    utilizationPercent: census.utilizationPercent,
    requirementBytes: requirement?.bytes ?? null,
    requirementSource: requirement?.source ?? "none",
    reserveBytes: CO_TENANT_RESERVE_MIB * 2 ** 20,
    admission: "fits",
    coTenants: census.coTenants.map((tenant) => ({
      pid: tenant.pid,
      name: tenant.name,
      type: tenant.type,
      usedBytes: tenant.usedMiB == null ? null : tenant.usedMiB * 2 ** 20,
      sm: tenant.sm,
      mem: tenant.mem,
      active: tenant.active,
    })),
  };
}

/** Write the admission census onto every record of a captured bundle, before it is checked. */
export async function recordCoTenantCensus(bundlePath, censusRecord) {
  const bundle = JSON.parse(await readFile(bundlePath, "utf8"));
  for (const record of bundle.records ?? []) record.coTenantCensus = censusRecord;
  await writeFile(bundlePath, `${JSON.stringify(bundle, null, 2)}\n`);
}

/**
 * Walk the runnable anchors in order: one `measure(row)` per cell, each result pushed and the
 * summary rewritten after every cell. A cell's failure is its result (`measureAnchor` returns
 * `capture_failed` and friends rather than throwing), so one bad cell never abandons the rest; only
 * `state.halt` (a proven-contaminated host, a Metal refusal) or an interrupt stops the walk.
 */
export async function walkAnchors(runnable, {
  measure,
  state,
  results = [],
  contamination = { streak: 0, signature: null, processes: null },
  writeSummary = async () => {},
  listProcesses = gpuComputeProcesses,
  say = (line) => process.stdout.write(line),
}) {
  for (const row of runnable) {
    if (state.halt) break;
    if (state.stopRequested) { results.push({ key: row.key, status: "not_started", reason: "interrupted" }); continue; }
    say(`\n=== ${row.key} (${results.length + 1}/${runnable.length}) ${new Date().toISOString()}\n`);
    const result = await measure(row);
    // sc-22738: name the foreign process, and stop once the host has proved itself contaminated.
    const contaminating = contaminationPids(result.reason);
    if (contaminating) {
      // Queried once per contaminated STREAK, not once per cell: the process set does not change
      // between two refusals four seconds apart, and this runs while the GPU is otherwise idle.
      contamination.processes ??= await listProcesses();
      result.reason = nameContaminatingProcesses(result.reason, contaminating, contamination.processes);
      const signature = contaminating.join(",");
      contamination.streak = signature === contamination.signature ? contamination.streak + 1 : 1;
      contamination.signature = signature;
      if (contamination.streak >= CONTAMINATION_ABORT_STREAK) {
        state.halt = contaminatedHostHalt(contaminating, contamination.processes);
      }
    } else {
      contamination.streak = 0;
      contamination.signature = null;
      contamination.processes = null;
    }
    results.push(result);
    say(`--- ${row.key}: ${result.status}${result.reason ? ` (${result.reason})` : ""} in ${result.seconds}s\n`);
    await writeSummary();
  }
  return results;
}

export async function measureAnchor(row, context) {
  // `platform` decides ONLY whether this capture runs under the footprint guard (`guardsCapture`),
  // and defaults to the host's. It is overridable for the same reason `guardsCapture` takes the
  // parameter at all: the candle campaign runs on Windows and the MLX one on a Mac, so the
  // UNGUARDED branch below is a branch no developer machine and no macOS lane ever takes — which
  // is exactly how it shipped for months with no wall-clock bound on it (sc-22738).
  const { args, inferencePin, campaignDir, campaignPrefix, workDir, state, root = ROOT, platform = process.platform, withMetalExecutionLease = withMacMetalExecutionLease } = context;
  const slug = anchorSlug(row.key);
  const log = new Log(path.join(workDir, "logs", `${slug}.log`));
  const captureOutput = path.join(workDir, "captures", `${slug}.json`);
  const rawLogDir = path.join(workDir, "raw", slug);
  const evidenceRelative = `${campaignDir}/${slug}-evidence.json`;
  // sc-22738: a hard stop's bundle is a SEPARATE file from a completed capture's. The two state
  // different things about the same cell and a later completed capture must be able to land beside
  // the bound rather than overwrite it.
  const exceededOutput = path.join(workDir, "captures", `${slug}-exceeded.json`);
  const exceededEvidenceRelative = `${campaignDir}/${slug}-exceeded-evidence.json`;
  const started = Date.now();
  // sc-22738: the previous ATTEMPT's Metal refusal, read once and cleared here, so this anchor's own
  // outcome is the only thing that can leave the flag set for the anchor after it. Read at the top
  // rather than cleared on every exit path: there are eight of those, and a missed one would silently
  // turn "two in a row" into "two in this run".
  const previousMetalRefusal = state.metalRefusedLast ?? null;
  state.metalRefusedLast = null;
  // sc-22738: the Dockerfile moves with the packaged-source list, on BOTH commit paths — an embed
  // the image does not copy is a red `platform-review-contracts` suite on a commit already made.
  const touched = [ANCHOR_STORE_PATH, PACKAGED_SOURCES_PATH, DOCKERFILE_PATH];
  const exec = (command, commandArgs, options = {}) => run(command, commandArgs, { cwd: root, ...options });
  const gitAt = (gitArgs) => git(gitArgs, root);
  const created = [];
  const finish = async (status, reason = null) => {
    await log.flush();
    return { key: row.key, status, reason, seconds: Math.round((Date.now() - started) / 1000), log: log.file };
  };

  const env = { ...process.env, ...row.env };
  if (row.tierRoot) {
    // sc-22738 (CUDA run 34272596969). EVERY way the inventory can refuse this root is a per-cell
    // status. The classifier now rejects an empty tree before booking the cell, so reaching this
    // arm means the tree changed under the walk or the inventory found something else it cannot
    // hash (a symlink escaping the hub, an entry that resolves to a non-file). Whatever the cause,
    // it says one thing about ONE cell — it must never be allowed to abort the walk and throw away
    // every anchor the run has not reached yet, which is exactly what it did at cell 61 of 132.
    let inventory;
    try {
      inventory = await hashAnchorInventory(row);
    } catch (error) {
      return finish("weights_missing", inventoryUnusableReason(row.tierRoot, error));
    }
    env.SCENEWORKS_MEMORY_MODEL_BYTES = String(inventory.bytes);
    env.SCENEWORKS_MEMORY_MODEL_INVENTORY_SHA256 = inventory.sha256;
    // The same digest a hard stop's artifact binding cites, so a bound names the exact weight files
    // the guarded render had open rather than a revision that could resolve to several trees.
    if (row.artifact) row.artifact = { ...row.artifact, inventorySha256: inventory.sha256 };
  }
  if (row.sourceCapture) {
    env.SCENEWORKS_MEMORY_CAPTURE_DIR = rawLogDir;
    env.SCENEWORKS_MEMORY_SOURCE_PATH_PREFIX = campaignPrefix;
  }

  // 3..7. ingest + derive + commit — the SAME path for a completed capture and for a footprint
  //        hard stop's measured lower bound (sc-22738). Both put a bundle under the campaign
  //        directory, compile it into the Rust loader's source list, re-derive the store, stamp
  //        every currency key and regenerate the matrix; only the bundle's contents and the commit
  //        subject differ. Any failure rolls the tree back to HEAD so the next anchor still starts
  //        clean; the raw capture stays in the work dir for a by-hand ingest.
  const ingestAndCommit = async ({ captureOutput: input, evidenceRelative: target, sourceRoot, status, subject, message }) => {
    try {
      await mkdir(path.join(root, campaignDir), { recursive: true });
      created.push(target);
      await exec(process.execPath, [
        HARNESS, "ingest", "--input", input, ...sourceRoot, "--output", target,
      ], { log });
      if (row.sourceCapture && status === "committed") {
        const receipts = path.join(rawLogDir, campaignDir);
        try {
          for (const name of await readdir(receipts)) {
            // sc-22738: the session's log + request pair is the committed receipt; the rendered
            // selected/reference outputs beside them are not — the bundle's `outputs[]` already
            // names each one's digest, byte length, geometry and frames, verified at ingest above.
            if (receiptDisposition(name) !== "receipt") {
              const { size } = await stat(path.join(receipts, name));
              log.write(`excluded rendered output ${name} (${size} bytes): its digest, length and geometry are the evidence\n`);
              continue;
            }
            created.push(`${campaignDir}/${name}`);
            await cp(path.join(receipts, name), path.join(root, campaignDir, name), { force: false, errorOnExist: true });
          }
        } catch (error) {
          fail(`copy physical receipts from ${receipts}: ${error.message}`);
        }
      }
      await writePackagedSource(root, target);
      // The same corpus, into both Docker builder contexts. Idempotent, so a re-ingest of a bundle
      // already packaged rewrites nothing.
      const dockerfile = await readFile(path.join(root, DOCKERFILE_PATH), "utf8");
      await writeFile(path.join(root, DOCKERFILE_PATH), insertEvidenceCopy(dockerfile, target));
      await extractSeedingNewAnchors(exec, root, log);
      await exec(process.execPath, [
        "scripts/anchor-loader-closure.mjs", "--repo", path.resolve(args.inferenceRepo), "--stamp-anchors",
      ], { log });
      const stamped = JSON.parse(await readFile(path.join(root, ANCHOR_STORE_PATH), "utf8"));
      const seeded = [...stamped.anchors, ...(stamped.regimeAnchors ?? []), ...(stamped.exceededBounds ?? [])]
        .some((entry) => entry.source?.loaderClosureDigest === SEED_DIGEST);
      if (seeded) {
        fail("a seeded placeholder currency key survived --stamp-anchors; refusing to commit it");
      }

      // sc-22738: nothing over the staging ceiling reaches the index, whatever put it there.
      await assertStageable(root, [...touched, ...created]);
      // `-f`: the harness's `<session>.log` receipt matches the blanket `*.log` ignore rule.
      await gitAt(["add", "-f", "--", ...touched, ...created]);
      const stray = await gitAt(["status", "--porcelain"]);
      const unstaged = stray.split("\n").filter((line) => line && line[1] !== " ");
      if (unstaged.length > 0) fail(`post-steps changed paths this run does not own:\n${unstaged.join("\n")}`);
      await gitAt(["commit", "--quiet", "-m", message]);
      state.commits.push(await gitAt(["rev-parse", "--short", "HEAD"]));
      return finish(status);
    } catch (error) {
      log.write(`\nROLLBACK (${subject}): ${error.message}\n`);
      try {
        // Unstage first: `checkout --` restores from the INDEX, which already holds the staged edits.
        await exec("git", ["reset", "--quiet", "--", ...touched, ...created], { log }).catch(() => {});
        await exec("git", ["checkout", "--quiet", "--", ...touched], { log });
        for (const relative of created) await rm(path.join(root, relative), { recursive: true, force: true });
        if (!(await gitIsClean(root))) fail("tree is still dirty after rollback; stop here");
      } catch (rollbackError) {
        state.halt = `rollback failed for ${row.key}: ${rollbackError.message}`;
      }
      // SW-F363: the step log is the only window a CI run gives into an ingest failure.
      process.stdout.write(
        `--- ${row.key}: ingest failed (${subject}); last ${INGEST_STDERR_TAIL_LINES} stderr lines:\n`
          + `${stderrTail(error)}\n--- end ${row.key} ingest stderr\n`,
      );
      return finish("ingest_failed", failureReason(error));
    }
  };

  // 1. capture — detached from the terminal's process group so a Ctrl-C here does not reach the
  //    adapter mid-command-buffer; the loop stops after the anchor in flight instead.
  const captureArgs = [
    HARNESS, "capture", "--plan", PLAN_PATH, "--anchor", row.key,
    "--provider-command", JSON.stringify(providerCommand(args.adapter)),
    "--sceneworks-repo", root, "--inference-repo", path.resolve(args.inferenceRepo),
    "--output", captureOutput,
  ];
  if (row.sourceCapture) captureArgs.push("--raw-log-dir", rawLogDir, "--source-path-prefix", campaignPrefix);
  if (row.ltx25SnapshotRoot) captureArgs.push("--ltx25-snapshot-root", row.ltx25SnapshotRoot);
  if (row.ltx25TierSnapshotRoot) captureArgs.push("--ltx25-tier-snapshot-root", row.ltx25TierSnapshotRoot);
  const watchdogEvents = path.join(workDir, "logs", `${slug}-watchdog.jsonl`);
  const providerStderrFile = path.join(workDir, "logs", `${slug}-provider-stderr.txt`);
  // The host's Metal wired ceiling as THIS anchor's probe read it, kept for the refusal arm below:
  // the bound is keyed on the limit the refused render actually ran under, not on a later reading.
  let probedHardware = null;
  // sc-22738: this probe's wall-clock budget, resolved once so the guard, the failure arm and the
  // log all name the same figure.
  const budgetMinutes = probeBudgetMinutes(row, args.probeBudgetMinutes);
  const guarded = guardsCapture(row.key, platform);
  // sc-22738: the runner's OWN bound on this probe's process tree. On the guarded lane it sits
  // behind the guard's deadline; everywhere else it is the only thing that can end a wedge. See
  // `probeTimeoutMs` for the run it was written for.
  const timeoutMs = probeTimeoutMs(budgetMinutes, guarded);
  const cardGpu = (context.coTenantGpu ?? coTenantGpu)(row, env);
  let coTenantRefusal = null;
  // SW-6138: admit by FIT. The cell waits (bounded) for an active co-tenant to go idle or for memory
  // to free, then refuses by name; an idle co-tenant is recorded and never blocks.
  let admission = null;
  let requirement = null;
  try {
    for (let attempt = 1; ; attempt += 1) {
    // A contaminated attempt invalidates its earlier admission. Recheck the card before retrying.
    if (cardGpu !== null) {
      // An unreadable store or manifest leaves the requirement unknown, which the rule handles
      // conservatively (near-empty card only); it never turns into an admission.
      // Codex P2 on #3538: the census (nvidia-smi) can time out or return unreadable output. That is
      // a failure of THIS cell's admission, never of the walk: it is caught here, reported by name as
      // `capture_failed`, and never admits (fail closed). Uncaught, it escaped `measureAnchor` and
      // abandoned every remaining cell without reaching the summary.
      try {
        requirement ??= captureRequirement(row, {
          store: await readFile(path.join(root, ANCHOR_STORE_PATH), "utf8").then(JSON.parse).catch(() => null),
          models: context.models ?? await readManifestModels(root).catch(() => []),
        });
        admission = await (context.admitCard ?? admitCard)(cardGpu, requirement, { env });
      } catch (error) {
        log.write(`card admission GPU ${cardGpu}: census failed -> REFUSED: ${failureReason(error)}\n`);
        return finish("capture_failed", `GPU ${cardGpu} admission census failed, so the capture was not admitted: ${failureReason(error)}`.slice(0, FAILURE_REASON_LIMIT));
      }
      const tenants = admission.census.coTenants.map((tenant) => `${tenant.pid} ${tenant.name} ${tenant.usedMiB ?? "N/A"} MiB sm ${tenant.sm} mem ${tenant.mem}`).join("; ") || "none";
      log.write(`card admission GPU ${cardGpu}: free ${admission.census.freeMiB}/${admission.census.totalMiB} MiB, required ${admission.requiredMiB ?? "unknown"} MiB (${requirement.source}), co-tenants: ${tenants}${admission.admitted ? " -> admitted" : ` -> REFUSED: ${admission.reasons.join("; ")}`}\n`);
      if (!admission.admitted) {
        return finish("capture_failed", `GPU ${cardGpu} did not admit the capture within ${Math.round(CO_TENANT_ADMISSION_WAIT_MS / 60_000)} min: ${admission.reasons.join("; ")}`.slice(0, FAILURE_REASON_LIMIT));
      }
    }
    const before = cardGpu === null ? null : await (context.sampleCardBaseline ?? sampleCardBaseline)(cardGpu, { env });
    const monitor = cardGpu === null ? null : (context.monitorCoTenants ?? monitorCoTenants)(cardGpu, before.compute ?? [], { env, residentFb: admission?.census.residentFb ?? new Map() });
    let activity = [];
    try {
    await withMetalExecutionLease(budgetMinutes * 60, async () => {
    if (guarded) {
      // sc-22738: every Darwin capture runs inside the footprint hard stop, with ceilings derived
      // from the adapter's own probe for this host and the incident — see `watchdogGuard`.
      const hardware = await probeAdapter(providerCommand(args.adapter), {
        cwd: root, env, wiredLimitRequired: anchorParts(row.key).backend === "mlx",
      });
      probedHardware = hardware;
      const guard = watchdogGuard({ hardware, eventFile: watchdogEvents, budgetMinutes });
      // The guard APPENDS to its event log; this capture's verdict must not read an earlier one's.
      await rm(watchdogEvents, { force: true });
      log.write(`$ /usr/bin/python3 ${guard.join(" ")} -- node ${captureArgs.join(" ")}\n`);
      await exec("/usr/bin/python3", [...guard, "--", process.execPath, ...captureArgs], { env, log, detached: true, timeoutMs });
    } else {
      log.write(`$ node ${captureArgs.join(" ")}\n`);
      await exec(process.execPath, captureArgs, { env, log, detached: true, timeoutMs });
    }
    });
    } finally {
      // Stopped on every path, so a failed capture never leaves the poller running.
      if (monitor) activity = await monitor.stop();
    }
    if (cardGpu === null) break;
    const after = await (context.settledCardBaseline ?? settledCardBaseline)(cardGpu, before, { sample: context.sampleCardBaseline ?? sampleCardBaseline, env });
    const shift = [coTenantShift(before, after), ...activity].filter(Boolean).join("; ") || null;
    log.write(`co-tenant bracket GPU ${cardGpu} attempt ${attempt}: before ${JSON.stringify(before.samples)} after ${JSON.stringify(after.samples)}${shift ? ` MOVED: ${shift}` : " held"}\n`);
    if (!shift) break;
    process.stdout.write(`--- ${row.key}: co-tenant changed the card during attempt ${attempt}/${CO_TENANT_ATTEMPTS} (${shift})${attempt < CO_TENANT_ATTEMPTS ? "; discarding it and retrying" : ""}\n`);
    if (attempt >= CO_TENANT_ATTEMPTS) { coTenantRefusal = shift; break; }
    await rm(captureOutput, { force: true });
    if (row.sourceCapture) await rm(rawLogDir, { recursive: true, force: true });
    }
  } catch (error) {
    // A hard stop is recorded in the guard's event log, not on stderr: name it on the row.
    const hardStop = await watchdogHardStop(watchdogEvents);
    // sc-22738 review: WHAT THIS STOPPED RUN NEVERTHELESS MEASURED, read BEFORE the runner's own
    // backstop gets to speak. The guard writes its footprint bound —
    // `physical_footprint_at_or_above_<ceiling>:observed_<footprint>`, the line that becomes
    // `committed_exceeded` — the instant it fires, and the reap that follows can then wedge past
    // `RUNNER_BACKSTOP_GRACE_SECONDS`. Returning on `timedOut` before reading the log threw that
    // measured bound away and reported a cell that had recorded NOTHING.
    //
    // Narrow ON PURPOSE, to a FOOTPRINT stop and to the Metal refusal, the only two things a
    // stopped run can have measured. Anything else in the log is a stop, not a measurement — and
    // one of them is the runner's OWN doing: `stopProcessTree` SIGTERMs the guard, which writes
    // `monitor_signal_SIGTERM` on its way out, so a looser predicate would feed the runner's own
    // kill into `record-exceeded` as if it were a bound.
    const measuredBound = measuredFootprintBound(hardStop);
    // `!hardStop` is the pre-existing rule and stays: a refusal is the terminal event only when the
    // guard stopped nothing. On a runner stop that means a refusal whose adapter then WEDGED — the
    // guard's `monitor_signal_SIGTERM` is in the log by then — reports `runtime_budget_exceeded`
    // and leaves the cell runnable, which costs a re-run and states nothing false. The one witnessed
    // refusal (`flux2_dev:bf16:mlx`) exited 1 rather than wedging, so this pairing has never
    // occurred; widening the rule would change the arms below, which are about a guard that fired.
    const refused = !hardStop && guarded && metalSubmissionsIgnored(error.stderr ?? error.message);
    // sc-22738 (run 34356681566): the RUNNER's own wall-clock backstop fired, having measured
    // nothing. On the unguarded lanes there is no event log at all, and on the guarded one this arm
    // is reached only when the guard did not stop the group within its own deadline plus the whole
    // escalation — in both cases what the runner knows is that it killed the tree, not anything
    // about memory. Same claim as the guard's runtime stop, so it is the SAME terminal status and
    // the same reason sentence: nothing measured, nothing recorded, cell stays `runnable`, walk
    // continues with the next cell.
    if (error.timedOut && !measuredBound && !refused) {
      return finish(
        "runtime_budget_exceeded",
        runtimeBudgetExceededReason({
          row,
          budgetMinutes,
          peak: guarded ? await watchdogPeakFootprint(watchdogEvents) : null,
          ceiling: probedHardware ? `${watchdogCeilings(probedHardware).maxFootprintBytes}-byte ceiling` : null,
          stoppedBy: "runner",
          stoppedAtSeconds: Math.round(error.timeoutMs / 1000),
        }),
      );
    }
    // sc-22738 (2026-09-07): a WALL-CLOCK stop, and the one hard stop that is NOT a measurement.
    //
    // The guard killed this group on exactly the path a footprint stop takes — same escalation,
    // same post-stop census — but for a different reason: the probe ran out of time, wherever its
    // footprint happened to be. `scail2_14b:bf16:mlx` sat flat at 93.5 GB under a 94.82 GB ceiling
    // for 90 minutes (a render in progress, it turned out — see `PROBE_BUDGET_MINUTES`); the
    // footprint it was sitting at is not a line it was witnessed to CROSS, and
    // recording it as `exceededBounds` would state a lower bound the run never established and make
    // production refuse hosts on it. So this arm returns BEFORE the two bound-recording arms below,
    // records nothing, commits nothing, and leaves the cell `runnable` for the next `--list`: no
    // bundle means no `records` and no bound for the classifier to read. The peak is reported for
    // the operator's judgment only — a probe that wedged at the ceiling is a different problem from
    // one that wedged at 3 GB — and is deliberately not written anywhere.
    const guardStopSeconds = runtimeBudgetStopSeconds(hardStop);
    if (guardStopSeconds !== null) {
      const peak = await watchdogPeakFootprint(watchdogEvents);
      const ceiling = probedHardware
        ? `${watchdogCeilings(probedHardware).maxFootprintBytes}-byte ceiling`
        : "the guard's ceiling";
      return finish(
        "runtime_budget_exceeded",
        runtimeBudgetExceededReason({ row, budgetMinutes, peak, ceiling, stoppedAtSeconds: guardStopSeconds }),
      );
    }
    // sc-22738 (measured 2026-09-06): the SECOND way a run ends having measured a bound. Metal
    // refused this process's submissions once its working set reached the host's wired limit —
    // `flux2_dev:bf16:mlx` at 775 s, sampled peak 86,988,010,336 against an 87,044,670,532-byte
    // limit — while the guard, whose kill line is far higher and whose quantity counts non-Metal
    // pages too, never fired. Nothing in the event log names it, so the adapter's own stderr is the
    // witness, and until now it read as an ordinary `capture_failed` while production went on
    // admitting the identical request at the ladder's bf16 rung.
    // sc-22738: the THIRD way a capture ends without being a walk failure. The pinned engine's own
    // production loader refused the shipped artifact — checked BEFORE the two memory arms, because
    // a load that never completed cannot have measured or exceeded anything, and neither the guard
    // nor Metal has any part in it. See `ARTIFACT_UNSUPPORTED`.
    const artifact = artifactUnsupported(error.stderr ?? error.message);
    if (artifact) {
      return finish("artifact_unsupported", `${artifact.provider} ${artifact.tier}: ${artifact.reason}`.slice(0, FAILURE_REASON_LIMIT));
    }
    // Whether the PREVIOUS anchor of this run refused the same way; cleared for every anchor at the
    // top of its own attempt, so the count is over consecutive attempts rather than over the run.
    const refusedBefore = previousMetalRefusal;
    if (refused) state.metalRefusedLast = row.key;
    if (!hardStop && !refused) return finish("capture_failed", failureReason(error));
    // DISCRIMINATE THE SCOPE. One refusal is process-scoped: Metal ignored the submissions of the
    // process that had exhausted the wired limit, and the next anchor committed normally four
    // minutes later. The SAME string is also what a wedged HOST says — the GPU stays in the
    // error state and refuses every process until the machine is rebooted (`SubmissionsIgnored`
    // has two scopes) — and on a wedged host every remaining anchor would "measure" a bound at
    // whatever footprint it happened to reach, filling the store with inequalities about the
    // driver rather than about the models. Two in a row is the discriminator: it stops the walk
    // and names the reboot instead of recording a second bound.
    if (refused && refusedBefore) {
      state.halt =
        `${refusedBefore} and then ${row.key} both failed with the Metal submissions-ignored `
        + "refusal: two consecutive refusals are a WEDGED HOST, not two process-scoped bounds. The "
        + "GPU stays in its error state until the machine is REBOOTED; reboot, then re-run the walk. "
        + "No bound was recorded for either anchor beyond the first.";
      return finish("capture_failed", `${METAL_REFUSAL} on the anchor after ${refusedBefore}; halting the walk`);
    }
    const cause = hardStop ?? METAL_REFUSAL;
    // sc-22738: the run established one fact — this cell's peak is AT LEAST the footprint the
    // guard saw — and until now that fact died with the process. Record it as evidence through
    // the same check → ingest → extract → stamp → matrix → commit path a completed capture takes,
    // so production stops admitting the request the host had to kill.
    if (!row.artifact) {
      return finish("capture_failed", `${cause}; no artifact binding for this row to bound it against`);
    }
    if (!args.commit) return finish("exceeded", cause);
    // The refusal arm's witness is the adapter's stderr, so it is written out for the harness to
    // re-check and hash rather than passed through a shell argument.
    const refusalArgs = [];
    if (refused) {
      await writeFile(providerStderrFile, String(error.stderr ?? error.message ?? ""));
      refusalArgs.push(
        "--provider-stderr", providerStderrFile,
        "--wired-limit-bytes", String(probedHardware?.wiredLimitBytes ?? 0),
      );
    }
    try {
      await exec(process.execPath, [
        HARNESS, "record-exceeded", "--plan", PLAN_PATH, "--anchor", row.key,
        "--provider-command", JSON.stringify(providerCommand(args.adapter)),
        "--sceneworks-repo", root, "--inference-repo", path.resolve(args.inferenceRepo),
        "--watchdog-events", watchdogEvents,
        "--artifact", JSON.stringify(row.artifact),
        ...refusalArgs,
        "--output", exceededOutput,
      ], { env, log });
    } catch (recordError) {
      return finish("capture_failed", `${cause}; recording it failed: ${failureReason(recordError)}`);
    }
    return ingestAndCommit({
      captureOutput: exceededOutput,
      evidenceRelative: exceededEvidenceRelative,
      sourceRoot: [],
      status: "committed_exceeded",
      subject: `exceeded bound for ${row.key}`,
      message:
        `chore(${args.campaign}): record the ${row.key} ${refused ? "Metal refusal" : "footprint hard stop"} as a measured bound\n\n` +
        `Captured by scripts/measure-memory-catalog.mjs at inference ${inferencePin}. ` +
        `${cause}. Evidence: ${exceededEvidenceRelative}; anchor store and currency stamp ` +
        "regenerated.",
    });
  }

  if (coTenantRefusal) {
    return finish("capture_failed", `co-tenant changed the card in all ${CO_TENANT_ATTEMPTS} attempts, so the peak would be contaminated: ${coTenantRefusal}`.slice(0, FAILURE_REASON_LIMIT));
  }
  // SW-6138: every record carries the census it was admitted under, so a peak measured beside an
  // idle app is auditable from the committed evidence alone.
  if (admission) await recordCoTenantCensus(captureOutput, coTenantCensusRecord(admission, requirement));
  // 2. check the raw bundle before touching the tree.
  const sourceRoot = row.sourceCapture ? ["--source-root", rawLogDir] : [];
  try {
    await exec(process.execPath, [HARNESS, "check", "--input", captureOutput, ...sourceRoot], { log });
    const rawBundle = await readFile(captureOutput, "utf8").catch((err) => {
      if (row.modelId === "ideogram_4_6_dev") throw err;
      return null;
    });
    if (rawBundle !== null) {
      const { records } = JSON.parse(rawBundle);
      const [record] = records ?? [];
      const ideogramIncomplete =
        row.modelId === "ideogram_4_6_dev"
        && (!Array.isArray(records) || records.length !== 1 || !["runtime_complete", "complete"].includes(record?.status));
      const gatedBeforeExecution =
        Array.isArray(records)
        && records.some((item) => item?.status === "gated" || item?.diagnostics?.execution === "gated_before_execution");
      if (ideogramIncomplete || gatedBeforeExecution) {
        const blockers = record?.diagnostics?.blockers?.join("; ");
        fail(blockers || `${row.key} anchor did not complete a measured render (status=${record?.status ?? "missing"})`);
      }
    }
  } catch (error) {
    return finish("check_failed", failureReason(error));
  }
  // A no-commit run ends here: ingesting would dirty the tree and make the harness refuse every
  // later anchor in the same run (`complete evidence cannot come from a dirty repository`).
  if (!args.commit) return finish("captured");

  return ingestAndCommit({
    captureOutput,
    evidenceRelative,
    sourceRoot,
    status: "committed",
    subject: `anchor ${row.key}`,
    message:
      `chore(${args.campaign}): measure ${row.key} memory anchor\n\n` +
      `Captured by scripts/measure-memory-catalog.mjs at inference ${inferencePin}. ` +
      `Evidence: ${evidenceRelative}; anchor store and currency stamp regenerated.`,
  });
}

// ---------------------------------------------------------------------------------------------
// The run
// ---------------------------------------------------------------------------------------------

export async function planRun(args, root = ROOT) {
  const plan = await readPlan(root);
  const models = await readManifestModels(root);
  // sc-25690: store anchors first, then the task-route cells the store cannot carry.
  const current = new Map([
    ...(await readTaskRouteCurrency(root)),
    ...(await readMatrixCurrency(root)),
    ...(await readRegimeAnchorCurrency(root)),
  ]);
  const campaign = args.campaign ?? `catalog-${new Date().toISOString().slice(0, 10)}`;
  const campaignDir = `docs/calibration/${campaign}`;
  const captured = await capturedInCampaign(root, campaignDir);
  // sc-22738: measured lower bounds are campaign-independent — they live in the committed store, not
  // under one campaign directory — so a bound recorded by an earlier campaign still speaks for the
  // cell as long as its currency key is the pinned one.
  const bounds = await readExceededBounds(root);
  const declaredLanes = await readDeclaredLanes(root);
  const declaredProviders = await readDeclaredProviders(root);
  const hubs = hubRoots(args.hfCache);
  // sc-22729: the engine's own SDXL route table, read from the pinned inference checkout. `null`
  // when there is none to read — see `SDXL_ROUTES_UNCHECKED`.
  const sdxlRoutes = await readSdxlCandleRoutes(args.inferenceRepo ?? process.env.INFERENCE_REPO);
  // sc-22738: which Wan MLX routes the pinned loader actually seals a receipt for. `null` when there
  // is no checkout to read — see `WAN_MLX_SEAL_UNCHECKED`.
  const wanMlxSealed = await readWanMlxSealedProviders(args.inferenceRepo ?? process.env.INFERENCE_REPO);
  const keys = Object.keys(plan.anchors).sort();
  if (args.anchors) {
    for (const key of args.anchors) if (!plan.anchors[key]) fail(`--anchors names ${key}, which the plan does not declare`);
  }
  for (const model of args.models ?? []) {
    if (!keys.some((key) => anchorParts(key).modelId === model)) fail(`--model ${model} matches no plan anchor`);
  }
  const context = { models, backend: args.backend, hubs, current, captured, bounds, declaredLanes, declaredProviders, sdxlRoutes, wanMlxSealed, affineRoots: args.affineRoots, nativeRoots: args.nativeRoots };
  // Everything the classifier states about one row AFTER `classifyAnchor` returns it, so a
  // re-classification following a fetch reaches exactly the same status a first pass would have.
  const settle = (row) => {
    // An unperformed route-revision comparison is reported on the row it did not happen for, so a
    // run without an inference checkout cannot silently look like a run that proved the engine agrees.
    if (row.routeCheck && ["runnable", "weights_missing"].includes(row.status)) {
      row.reason = row.reason ? `${row.reason}; ${row.routeCheck}` : row.routeCheck;
    }
    // sc-22738: currency is a FACT about the cell — its packaged anchor was minted under the loader
    // closure the pin loads — exactly as an exceeded bound is, so `--list` states it unconditionally.
    // `--list` reports what the catalog holds, not what one invocation would schedule, and reporting
    // the same cell `runnable` or `current` depending on a scheduling flag made the campaign's final
    // listing misread as a residue row an operator still owed a capture for. The RUN path is
    // unchanged: without `--skip-current` a current cell is still scheduled, because forcing a
    // re-measurement of a current anchor is what omitting the flag means.
    if (row.status === "runnable" && (args.list || args.skipCurrent) && row.current) {
      row.status = "current";
      row.reason = args.skipCurrent
        ? "anchor is current at the pinned inference revision (--skip-current)"
        : "anchor is current at the pinned inference revision; a run passing --skip-current would not schedule it";
    }
    return row;
  };
  const rows = [];
  for (const key of keys) {
    if (args.anchors && !args.anchors.includes(key)) continue;
    if ((args.models ?? []).length > 0 && !args.models.includes(anchorParts(key).modelId)) continue;
    const row = await classifyAnchor(key, plan.anchors[key], context);
    if (row.status === "other_backend" && !args.anchors) continue;
    rows.push(settle(row));
  }
  // sc-22738. `--download-missing` fetches the pinned snapshots the ALREADY-CLASSIFIED
  // `weights_missing` rows need, then asks the classifier again. Nothing else is touched: a
  // `runnable` row is never re-fetched, and a row refused for any other reason (no adapter arm, an
  // undeclared lane, an exceeded bound) is not a weights problem and gets no download.
  if (args.downloadMissing && rows.some(row => row.status === "weights_missing" && !row.affineProvision && !row.nativeProvision)) {
    // The FIRST --hf-cache root is the destination, because that is the root the operator named
    // for this box; with no --hf-cache at all it is whatever `hubRoots()` puts first, which is the
    // HF env convention and the same place the CLI would write on its own.
    const cacheRoot = hubs[0];
    process.stdout.write(`download-missing: destination hub root ${cacheRoot}\n`);
    // sc-22738: one probe, one warning, before any cell is silenced by it. `--dry-run` prints what
    // it WOULD fetch without running the CLI, so it is not gated on one being installed.
    const cli = args.dryRun ? null : await firstAvailableHfCli();
    if (!args.dryRun && !cli) {
      process.stdout.write(
        `::warning title=Hugging Face CLI missing::${DOWNLOAD_UNAVAILABLE_REASON}\n`,
      );
    }
    let fetchedAny = false;
    for (const [index, row] of rows.entries()) {
      if (row.status !== "weights_missing") continue;
      if (row.affineProvision || row.nativeProvision) continue; // The exact BF16 source is already on this host.
      if (!args.dryRun && !cli) {
        row.reason = `${row.reason} (download unavailable: ${DOWNLOAD_UNAVAILABLE_REASON})`;
        continue;
      }
      let activeRow = row;
      if (!args.dryRun && fetchedAny) {
        const refreshed = settle(await classifyAnchor(row.key, plan.anchors[row.key], context));
        if (refreshed.status !== "weights_missing") {
          rows[index] = refreshed;
          continue;
        }
        activeRow = refreshed;
      }
      const missingReason = activeRow.reason;
      // The CLI is the one the probe above already answered with (sc-22738). Passing it matters now
      // that a multi-glob target is several invocations: without it every one of them would re-walk
      // the candidate list and pay an ENOENT for a spelling this box is already known not to have.
      const outcome = await fetchAnchorSnapshots(activeRow, models, {
        cacheRoot, dryRun: args.dryRun, ...(cli ? { clis: [cli] } : {}),
        // A test seam only (no CLI flag): the backoff's waits, so a retried fetch is not 15 minutes.
        ...(args.fetchSleep ? { sleep: args.fetchSleep } : {}),
      });
      if (outcome.fetched.length > 0) fetchedAny = true;
      if (outcome.failed) {
        activeRow.reason = `${missingReason} (download failed: ${outcome.failed})`;
        rows[index] = activeRow;
        continue;
      }
      for (const note of outcome.unfetchable) process.stdout.write(`download: ${activeRow.key} not fetchable: ${note}\n`);
      // A dry run states what it WOULD fetch and changes no classification: nothing landed, so
      // re-classifying could only report the same missing root a second time.
      if (args.dryRun) continue;
      const reclassified = settle(await classifyAnchor(activeRow.key, plan.anchors[activeRow.key], context));
      if (reclassified.status === "weights_missing") {
        reclassified.reason = `${reclassified.reason} (after --download-missing fetched ${outcome.fetched.length} snapshot(s))`;
      }
      rows[index] = reclassified;
    }
  }
  return { plan, rows, campaign, campaignDir, campaignPrefix: campaignDir, hubs };
}

/** One `--dry-run` line: the strategy, parameters, overlay and load shape a row is captured at. */
export function dryRunCompositionLine(row) {
  const strategy = row.strategy ?? { rung: "?", engagedRungs: [], parameters: {} };
  return `strategy=${strategy.rung} engaged=[${strategy.engagedRungs.join(",")}] `
    + `parameters=${JSON.stringify(strategy.parameters ?? {})} overlay=${row.overlay ?? "?"} `
    + `loadShape=${row.loadShape ?? "?"}${row.regime ? ` regime=${row.regime}` : ""}`;
}

function table(rows, columns) {
  const widths = columns.map((column) => Math.max(column.length, ...rows.map((row) => String(row[column] ?? "").length)));
  const line = (cells) => cells.map((cell, index) => String(cell ?? "").padEnd(widths[index])).join("  ").trimEnd();
  return [line(columns), line(widths.map((width) => "-".repeat(width))), ...rows.map((row) => line(columns.map((column) => row[column])))].join("\n");
}

/** Derive each required tier once, outside the artifact upload directory. */
export async function provisionIdeogram46Campaign(rows, args, invoke = run) {
  if (args.dryRun || args.list) return null;
  const pending = new Map(rows
    .filter(row => canProvisionIdeogramAffine(row, args.skipCurrent))
    .map(row => [row.affineProvision.tier, row.affineProvision.source]));
  if (!pending.size) return null;
  const [command, ...argv] = providerCommand(args.adapter);
  const scratch = await mkdtemp(path.join(path.dirname(await realpath(args.workDir)), "ideogram-affine-"));
  const roots = new Map();
  const failures = new Map();
  for (const [tier, source] of pending) {
    const destination = path.join(scratch, tier);
    process.stdout.write(`provision: deriving Ideogram 4.6 ${tier} on CPU in private campaign storage\n`);
    try {
      const { stdout } = await invoke(command, argv, {
        input: JSON.stringify({ action: "provision_ideogram46_affine", tier, source, destination }),
      });
      const receipt = JSON.parse(stdout);
      if (receipt.tier !== tier || receipt.verified !== true) {
        throw new Error("adapter returned no verified affine pack receipt");
      }
      roots.set(tier, destination);
    } catch (error) {
      failures.set(tier, failureReason(error));
    }
  }
  return { scratch, roots, failures };
}

// Match the shipped identity loaders' immutable revisions (image_jobs/instantid.rs
// and pulid_candle.rs). Their first-use components are not backbone downloads.
const IDENTITY_SOURCES = Object.freeze({
  face: { repo: "SceneWorks/instantid-mlx", revision: "bca0cacf8e5e04529bb2b326a521361b02be84fd" },
  controlnet: { repo: "InstantX/InstantID", revision: "57b32dfee076092ad2930c71fd6d439c2c3b1820" },
  pulid: { repo: "guozinan/PuLID", revision: "492b1451255dc9d9bc3c857259690b5f8b998d4a" },
  pulidVision: { repo: "SceneWorks/pulid-flux-mlx", revision: "78ef91f977eae16d66fb191caf003154b7a0a0b8" },
});

async function stageCacheFile(input, output) {
  // Use the exact cache file directly where links are supported. An unprivileged
  // Windows runner may need a private, disposable copy.
  try { await symlink(await realpath(input), output, "file"); }
  catch (error) {
    if (process.platform !== "win32" || !["EPERM", "EACCES", "ENOTSUP"].includes(error.code)) throw error;
    await cp(input, output, { dereference: true });
  }
}

/** Inspect the pinned source and omit only repository metadata that the native seal rejects. */
async function cleanSdxlSnapshot(source, scratch) {
  let snapshot = path.resolve(source);
  while (path.basename(path.dirname(snapshot)) !== "snapshots") {
    const parent = path.dirname(snapshot);
    if (parent === snapshot) throw new Error(`SDXL source is not a pinned hub snapshot: ${source}`);
    snapshot = parent;
  }
  const repository = path.dirname(path.dirname(snapshot));
  if (!path.basename(repository).startsWith("models--") || !/^[a-f0-9]{40}$/.test(path.basename(snapshot))) {
    throw new Error(`SDXL source is not a pinned hub snapshot: ${source}`);
  }
  const trusted = await realpath(repository);
  const files = [];
  let needsStaging = false;
  async function visit(directory, relative, ancestors) {
    const canonical = await realpath(directory);
    if (!isInsideDirectory(trusted, canonical) || ancestors.includes(canonical)) {
      throw new Error(`SDXL source escapes its cache or contains a directory cycle: ${directory}`);
    }
    for (const entry of await readdir(directory, { withFileTypes: true })) {
      const input = path.join(directory, entry.name);
      const name = path.join(relative, entry.name);
      const physical = await realpath(input);
      if (!isInsideDirectory(trusted, physical)) throw new Error(`SDXL source escapes its cache: ${input}`);
      const metadata = await stat(physical);
      if (metadata.isDirectory()) {
        await visit(input, name, [...ancestors, canonical]);
        continue;
      }
      if (!metadata.isFile()) throw new Error(`SDXL source is not a regular file: ${input}`);
      if ([".gitattributes", ".gitignore"].includes(entry.name)) {
        needsStaging = true;
        continue;
      }
      if (entry.name.startsWith(".") || /\.(part|partial|tmp|lock|incomplete)$/.test(entry.name)) {
        throw new Error(`SDXL source contains a hidden or incomplete artifact: ${input}`);
      }
      files.push({ input, name, bytes: metadata.size });
    }
  }
  await visit(source, "", []);
  if (!files.length) throw new Error(`SDXL source has no loadable files: ${source}`);
  if (!needsStaging) return source;
  // Preserve the repository/revision/tier path axes checked by SdxlArtifactSeal.
  const destination = path.join(scratch, path.basename(repository), path.relative(repository, source));
  for (const { input, name, bytes } of files) {
    const output = path.join(destination, name);
    await mkdir(path.dirname(output), { recursive: true });
    await stageCacheFile(input, output);
    if ((await stat(output)).size !== bytes) throw new Error(`SDXL staged artifact changed size: ${input}`);
  }
  return destination;
}

/** Bind clean SDXL Candle sources once per campaign, before native artifact admission. */
export async function provisionSdxlCampaign(rows, args) {
  if (args.dryRun || args.list || args.backend !== "candle") return null;
  const selected = rows.filter(row => row.status === "runnable" && familyFor(row.modelId, row.provider)?.sdxlRoute);
  if (!selected.length) return null;
  const scratch = await mkdtemp(path.join(path.dirname(await realpath(args.workDir)), "sdxl-calibration-"));
  const prepared = new Map();
  for (const row of selected) {
    try {
      const sources = [row.tierRoot, ...SDXL_COMPONENTS.map(component => row.env[component.env])];
      const replacements = new Map();
      for (const source of sources) {
        if (!source) throw new Error("SDXL snapshot or component is missing");
        if (!prepared.has(source)) prepared.set(source, cleanSdxlSnapshot(source, scratch));
        replacements.set(source, await prepared.get(source));
      }
      row.tierRoot = replacements.get(row.tierRoot);
      for (const [name, value] of Object.entries(row.env)) {
        if (replacements.has(value)) row.env[name] = replacements.get(value);
      }
      for (const [source, destination] of replacements) {
        if (source !== destination) {
          row.roots.push({ label: "sealed SDXL source", path: destination });
          process.stdout.write(`provision: staged clean SDXL artifact ${destination}\n`);
        }
      }
    } catch (error) {
      row.status = "artifact_preflight_refused";
      row.reason = `SDXL snapshot preparation: ${failureReason(error)}`;
    }
  }
  return { scratch };
}

export async function provisionIdentityBundles(rows, args, hubs, fetch = runHubFetch) {
  if (args.dryRun || args.list) return null;
  const models = new Set(rows.filter(row => !(args.skipCurrent && row.current)).map(row => row.modelId));
  const bundles = [];
  if (models.has("instantid_realvisxl")) {
    bundles.push(["SCENEWORKS_INSTANTID_WEIGHTS", [[IDENTITY_SOURCES.face, INSTANTID_IDENTITY_BUNDLE_FILES]]]);
    bundles.push(["SCENEWORKS_INSTANTID_CONTROLNET", [[IDENTITY_SOURCES.controlnet, ["ControlNetModel/config.json", `ControlNetModel/${INSTANTID_CONTROLNET_WEIGHT_FILE}`]]]]);
  }
  if (models.has("pulid_flux_dev")) bundles.push(["SCENEWORKS_PULID_WEIGHTS", [
    [IDENTITY_SOURCES.pulid, ["pulid_flux_v0.9.1.safetensors"]],
    [IDENTITY_SOURCES.pulidVision, ["eva02_clip_l_336.safetensors", "bisenet_parsing.safetensors"]],
    [IDENTITY_SOURCES.face, ["scrfd_10g.safetensors", "arcface_iresnet100.safetensors"]],
  ]]);
  const missing = bundles.filter(([name]) => !process.env[name]);
  if (!missing.length) return null;
  const scratch = await mkdtemp(path.join(path.dirname(await realpath(args.workDir)), "identity-calibration-"));
  const bound = [], failures = new Map();
  for (const [name, sources] of missing) {
    try {
      const destination = path.join(scratch, name);
      await mkdir(destination);
      for (const [source, files] of sources) for (const file of files) {
        let input = null;
        for (const hub of hubs) {
          const candidate = snapshotPath(hub, source.repo, source.revision, file);
          if (await isFile(candidate)) { input = candidate; break; }
        }
        if (!input && args.downloadMissing) {
          const result = await fetch(HF_CLI_CANDIDATES, hfDownloadArgv(source, hubs[0], file));
          if (!result.ok) throw new Error(`${source.repo}@${source.revision} ${file}: ${result.reason}`);
          input = snapshotPath(hubs[0], source.repo, source.revision, file);
        }
        if (!input || !(await isFile(input))) throw new Error(`${source.repo}@${source.revision} is missing ${file}`);
        if (file.endsWith(".safetensors") && await validateSafetensorsHeader(input) !== null) throw new Error(`${file}: corrupt identity weights`);
        const output = path.join(destination, path.basename(file));
        await stageCacheFile(input, output);
      }
      process.env[name] = destination;
      bound.push(name);
    } catch (error) { failures.set(name, failureReason(error)); }
  }
  return { scratch, bound, failures };
}

/** Derive only missing native checkpoint packages, once per model/tier/backend. */
export async function provisionNativeCampaign(rows, args, invoke = run) {
  if (args.dryRun || args.list) return null;
  const pending = new Map(rows.filter(row => row.status === "weights_missing" && row.nativeProvision && !(args.skipCurrent && row.current))
    .map(row => [row.nativeProvision.coordinate, row.nativeProvision]));
  if (!pending.size) return null;
  const [command, ...argv] = providerCommand(args.adapter);
  const scratch = await mkdtemp(path.join(path.dirname(await realpath(args.workDir)), "native-calibration-"));
  const roots = new Map(), failures = new Map();
  for (const [coordinate, { coordinate: _, ...request }] of pending) {
    const destination = path.join(scratch, coordinate.replaceAll(":", "-"));
    process.stdout.write(`provision: deriving ${coordinate} from pinned source in private campaign storage\n`);
    try {
      const { stdout } = await invoke(command, argv, { input: JSON.stringify({ ...request, destination }) });
      const receipt = JSON.parse(stdout);
      if (receipt.tier !== request.tier || receipt.verified !== true) throw new Error("native conversion did not return a verified receipt");
      roots.set(coordinate, destination);
    } catch (error) { failures.set(coordinate, failureReason(error)); }
  }
  return { scratch, roots, failures };
}

function missingIdeogramAffine(row) {
  return row.status === "weights_missing" && row.modelId === "ideogram_4_6_dev"
    && (row.tier === "q4" || row.tier === "q8");
}

function canProvisionIdeogramAffine(row, skipCurrent) {
  return missingIdeogramAffine(row) && Boolean(row.affineProvision) && !(skipCurrent && row.current);
}

/** Exercise the native adapter's own weights-free contract check on the actual campaign cases. */
export async function validateCampaignPlan(rows, args, plan, invoke = run, artifactContracts = false, hardware = null) {
  const [command, ...argv] = providerCommand(args.adapter);
  const failures = [];
  let validated = 0;
  let artifactValidated = 0;
  const ltx25Artifacts = new Map();
  for (const row of rows) {
    if (row.status !== "runnable") continue;
    const planned = planAnchor(plan, row.key);
    const request = { action: artifactContracts ? "validate_artifact_plan" : "validate_plan", planned };
    if (hardware) request.hardware = hardware;
    if (row.ltx25SnapshotRoot) {
      request.weightsRoot = path.join(row.ltx25TierSnapshotRoot ?? row.ltx25SnapshotRoot,
        planned.target.transformerVariant ?? "distilled", planned.target.tier);
    }
    try {
      if (artifactContracts) args.artifactProgress?.(row.key, "checking");
      let env = { ...process.env, ...row.env };
      if (artifactContracts && row.ltx25SnapshotRoot) {
        const key = JSON.stringify([row.ltx25SnapshotRoot, row.ltx25TierSnapshotRoot]);
        if (!ltx25Artifacts.has(key)) {
          const cases = rows.filter(candidate => candidate.status === "runnable"
            && candidate.ltx25SnapshotRoot === row.ltx25SnapshotRoot
            && candidate.ltx25TierSnapshotRoot === row.ltx25TierSnapshotRoot)
            .map(candidate => planAnchor(plan, candidate.key));
          ltx25Artifacts.set(key, prepareLtx25CaptureArtifacts(row.ltx25SnapshotRoot, cases,
            undefined, row.ltx25TierSnapshotRoot));
        }
        env = ltx25ProviderEnvironment(await ltx25Artifacts.get(key), planned, env);
      }
      const { stdout } = await invoke(command, argv, {
        input: JSON.stringify(request), env,
        timeoutMs: artifactContracts ? Math.max(600_000, probeBudgetMinutes(row, args.probeBudgetMinutes) * 60_000) : 30_000,
      });
      const result = JSON.parse(stdout);
      if (result.valid !== true) throw new Error("native adapter did not validate the planned case");
      if (artifactContracts) {
        if (!['validated', 'deferred'].includes(result.artifactContract)) {
          throw new Error("native adapter omitted artifact contract validation disposition");
        }
        if (result.artifactContract === "validated") artifactValidated += 1;
        args.artifactProgress?.(row.key, result.artifactContract);
      }
      validated += 1;
    } catch (error) {
      failures.push({ key: row.key, reason: failureReason(error) });
      if (artifactContracts) args.artifactProgress?.(row.key, `refused: ${failureReason(error)}`);
    }
  }
  return { validated, failures, ...(artifactContracts ? { artifactValidated } : {}) };
}

/** Check every canonical endpoint with the native adapter, even if its weights are absent or
 * its historical anchor is already retained. Synthetic paths carry route shape only. */
export async function validateCanonicalCampaignPlan(catalog, args, plan, invoke = run) {
  const root = path.join(args.workDir, "unprovisioned");
  const rows = calibrationEndpointKeys(catalog, plan, args.backend).map(key => {
    const { modelId, tier } = parseAnchorKey(key);
    const row = { key, status: "runnable", env: {} };
    if (modelId === "ltx_2_5") row.ltx25SnapshotRoot = path.join(root, modelId);
    if (modelId === "ideogram_4_6_dev" && Object.hasOwn(IDEOGRAM46_NAMED_COMPONENTS, tier)) {
      const component = IDEOGRAM46_NAMED_COMPONENTS[tier];
      row.env[`SCENEWORKS_ADAPTER_COMPONENT_${component}`] = path.join(root, component);
    }
    return row;
  });
  return validateCampaignPlan(rows, args, plan, invoke);
}

async function assertNativeCampaignPlan(rows, args, plan) {
  const { validated, failures } = await validateCampaignPlan(rows, args, plan);
  process.stdout.write(`Native plan validation: ${validated} runnable case(s) passed; ${failures.length} failed\n`);
  if (failures.length) fail(`native calibration plan preflight refused dispatch:\n${table(failures, ["key", "reason"])}`);
}

export function applyArtifactPreflightFailures(rows, failures) {
  const refused = new Map(failures.map(({ key, reason }) => [key, reason]));
  return rows.map(row => refused.has(row.key)
    ? { ...row, status: "artifact_preflight_refused", reason: refused.get(row.key) }
    : row);
}

async function preflightArtifactCampaignPlan(rows, args, plan) {
  const hardware = rows.some(row => row.status === "runnable")
    ? await probeAdapter(providerCommand(args.adapter), { wiredLimitRequired: args.backend === "mlx" })
    : null;
  const { validated, artifactValidated, failures } = await validateCampaignPlan(rows, {
    ...args, artifactProgress: (key, result) => process.stdout.write(`Artifact preflight ${key}: ${result}\n`),
  }, plan, run, true, hardware);
  process.stdout.write(`Native artifact plan validation: ${artifactValidated}/${validated} case(s) validated against installed artifact admission; ${validated - artifactValidated} use the loaded check; ${failures.length} failed\n`);
  return applyArtifactPreflightFailures(rows, failures);
}

async function assertCanonicalCampaignPlan(catalog, args, plan) {
  const { validated, failures } = await validateCanonicalCampaignPlan(catalog, args, plan);
  process.stdout.write(`Canonical native plan validation: ${validated} case(s) passed; ${failures.length} failed\n`);
  if (failures.length) fail(`canonical calibration plan preflight refused dispatch:\n${table(failures, ["key", "reason"])}`);
}

export async function main(argv = process.argv.slice(2)) {
  const args = parseArgs(argv);
  const catalog = await loadMemoryCatalog();
  const plan = await readPlan();
  const coverage = calibrationInventory(catalog, plan,
    JSON.parse(await readFile(path.join(ROOT, ANCHOR_STORE_PATH), "utf8")), await readTaskRouteEvidence());
  if (coverage.errors.length && !args.list && !args.dryRun) {
    fail(`calibration catalog reconciliation refused dispatch:\n${table(coverage.errors, ["key", "status", "reason"])}`);
  }
  if (!args.anchors) args.anchors = calibrationEndpointKeys(catalog, plan, args.backend);
  let { rows, campaign, campaignDir, campaignPrefix, hubs } = await planRun(args);

  if (coverage.errors.length) {
    process.stdout.write(`\nCalibration catalog reconciliation:\n${table(coverage.errors, ["key", "status", "reason"])}\n`);
  }

  if (args.list) {
    process.stdout.write(`${table(rows, ["key", "status", "reason"])}\n`);
    const incomplete = coverage.models.filter((model) => ["canonical", "derived"].includes(model.status)).flatMap((model) => model.cells
      .filter((cell) => cell.backend === args.backend && (!cell.resident || !cell.optimized))
      .map((cell) => ({ key: cell.key, resident: cell.resident ? "retained measurement" : cell.plannedResident ? "planned" : "missing plan/evidence", optimized: cell.optimized ? "retained measurement" : cell.plannedOptimized ? "planned" : "missing plan/evidence", source: cell.parentKey ?? cell.key })));
    process.stdout.write(`\nCanonical endpoint coverage (including derived checkpoints):\n${table(incomplete, ["key", "resident", "optimized", "source"])}\n`);
    const variants = coverage.models.flatMap(model => model.pipelineCells ?? []);
    process.stdout.write(`\nVideo pipeline variants and decoders:\n${table(variants, ["key", "transformerVariant", "decoder", "resident", "optimized", "componentDeltaEvidence"])}\n`);
    const tasks = coverage.models.flatMap(model => model.cells.flatMap(cell => cell.separateTaskCaptures ?? []));
    process.stdout.write(`\nSeparate task capture currency:\n${table(tasks, ["slot", "status"])}\n`);
    const separate = coverage.models.filter((model) => ["separate_evidence", "component_only"].includes(model.status));
    process.stdout.write(`\nCatalog entries with separate calibration or component evidence:\n${table(separate, ["modelId", "type", "status", "reason"])}\n`);
    const separateCells = separate.flatMap((model) => model.cells.map((cell) => ({ modelId: model.modelId, ...cell })));
    process.stdout.write(`\nSeparate calibration lane evidence:\n${table(separateCells, ["modelId", "backend", "tier", "execution", "resident", "optimized", "catalogEvidence"])}\n`);
    const namedTiers = coverage.models.flatMap(model => (model.namedTiers ?? []).map(cell => ({ modelId: model.modelId, ...cell })));
    process.stdout.write(`\nNamed transformer tiers with separate evidence:\n${table(namedTiers, ["modelId", "backend", "tier", "residentGb", "stagedGb", "source"])}\n`);
    process.stdout.write(`\nNative training registrations:\n${table(coverage.training, ["provider", "backend", "modes", "evidence"])}\n`);
    if (coverage.errors.length) process.exitCode = 2;
    return;
  }

  const inferencePin = await compiledInferencePin();
  const preflight = [];
  if (coverage.errors.length) preflight.push(`${coverage.errors.length} unresolved calibration catalog coordinates; reconcile the plan before dispatch`);
  const inferenceRepo = path.resolve(args.inferenceRepo);
  const inferenceHead = await git(["rev-parse", "HEAD"], inferenceRepo).catch((error) => { preflight.push(`inference repo: ${error.message}`); return null; });
  if (inferenceHead && inferenceHead !== inferencePin) {
    preflight.push(`inference checkout is at ${inferenceHead.slice(0, 12)} but the adapter compiled INFERENCE_PIN ${inferencePin.slice(0, 12)}; git -C ${inferenceRepo} checkout ${inferencePin}`);
  }
  if (!(await gitIsClean(ROOT))) preflight.push("SceneWorks checkout is dirty; commit or stash first (the harness counts untracked paths)");
  if (inferenceHead && !(await gitIsClean(inferenceRepo))) preflight.push("inference checkout is dirty");
  await mkdir(args.workDir, { recursive: true });
  await assertOutsideRepo(args.workDir, ROOT);
  if (args.adapter) {
    const [binary] = providerCommand(args.adapter);
    try { await stat(binary); } catch { if (!args.adapter.trimStart().startsWith("[")) preflight.push(`adapter binary not found at ${args.adapter}`); }
  }
  if (args.backend === "candle" && !process.env.CUDA_VISIBLE_DEVICES) {
    preflight.push("CUDA_VISIBLE_DEVICES is unset; the CUDA capture host pins one visible device (the runbook keeps GPU 1 visible)");
  }
  const branch = await git(["branch", "--show-current"]);
  if (args.commit && (branch === "main" || branch === "")) preflight.push(`refusing to commit measurements onto ${branch || "a detached HEAD"}; check out a story branch`);

  process.stdout.write(`campaign ${campaign} → ${campaignDir}\nhub roots: ${hubs.join(", ")}\n`);
  process.stdout.write(`${table(rows, ["key", "status", "reason"])}\n\n`);
  if (args.dryRun) {
    // SW-F363: the composition EVERY listed row is captured at — runnable or not — so a regime row
    // reads as a different render of its cell rather than a duplicate key, on any host.
    for (const row of rows) process.stdout.write(`${row.key}: ${dryRunCompositionLine(row)}\n`);
    process.stdout.write("\n");
    const runnable = rows.filter(row => row.status === "runnable");
    const affine = new Set(rows.filter(row => canProvisionIdeogramAffine(row, args.skipCurrent)).map(row => row.tier));
    for (const tier of affine) process.stdout.write(`would derive Ideogram 4.6 ${tier} on CPU from installed BF16 after preflight\n`);
    const native = new Set(rows.filter(row => row.nativeProvision && !(args.skipCurrent && row.current)).map(row => row.nativeProvision.coordinate));
    for (const coordinate of native) process.stdout.write(`would provision ${coordinate} from its pinned source after preflight\n`);
    for (const row of runnable) {
      process.stdout.write(`${row.key}\n  sourceCapture=${row.sourceCapture} physical=${row.physical} ltx25=${Boolean(row.ltx25SnapshotRoot)} budget=${probeBudgetMinutes(row, args.probeBudgetMinutes)}m\n`);
      for (const root of row.roots) process.stdout.write(`  ${root.label}: ${root.path}\n`);
      for (const [name, value] of Object.entries(row.env)) process.stdout.write(`  ${name}=${value}\n`);
    }
    if (preflight.length > 0) process.stdout.write(`\npreflight would refuse:\n- ${preflight.join("\n- ")}\n`);
    if (args.adapter && preflight.length === 0) {
      await assertCanonicalCampaignPlan(catalog, args, plan);
      await assertNativeCampaignPlan(rows, args, plan);
    }
    process.stdout.write(`\ndry run: ${runnable.length} anchor(s) would be captured, nothing executed\n`);
    if (coverage.errors.length) process.exitCode = 2;
    return;
  }
  if (preflight.length > 0) fail(`preflight:\n- ${preflight.join("\n- ")}`);
  await assertCanonicalCampaignPlan(catalog, args, plan);
  const provisioned = await provisionIdeogram46Campaign(rows, args);
  let native, identity, sdxl;
  try {
    native = await provisionNativeCampaign(rows, args);
    identity = await provisionIdentityBundles(rows, args, hubs);
    if (provisioned || native || identity) {
      ({ rows } = await planRun({ ...args, downloadMissing: false, affineRoots: provisioned?.roots, nativeRoots: native?.roots }));
    }
    sdxl = await provisionSdxlCampaign(rows, args);
    await assertNativeCampaignPlan(rows, args, plan);
    rows = await preflightArtifactCampaignPlan(rows, args, plan);
    await executeCampaign(rows, args, { inferencePin, campaign, campaignDir, campaignPrefix, provisioned, native, identity });
  } finally {
    if (sdxl) await rm(sdxl.scratch, { recursive: true, force: true });
    if (identity) {
      for (const key of identity.bound) delete process.env[key];
      await rm(identity.scratch, { recursive: true, force: true });
    }
    if (native) await rm(native.scratch, { recursive: true, force: true });
    if (provisioned) await rm(provisioned.scratch, { recursive: true, force: true });
  }
}

async function executeCampaign(rows, args, { inferencePin, campaign, campaignDir, campaignPrefix, provisioned, native, identity }) {
  const provisioningFailures = rows.flatMap(row => {
    if (row.status === "artifact_preflight_refused") {
      return [{ key: row.key, status: row.status, seconds: 0, reason: row.reason }];
    }
    if (args.skipCurrent && row.current) return [];
    if (row.nativeProvision && row.status === "weights_missing") {
      return [{ key: row.key, status: "weights_missing", seconds: 0, reason: native?.failures.get(row.nativeProvision.coordinate) ?? row.reason }];
    }
    if (!missingIdeogramAffine(row) || (!args.downloadMissing && !row.affineProvision)) {
      if (row.status !== "weights_missing" && !["no_adapter_arm", "harness_unsupported", "lane_undeclared", "provider_undeclared"].includes(row.status)) return [];
      return [{ key: row.key, status: row.status, seconds: 0, reason: row.reason }];
    }
    const failure = provisioned?.failures.get(row.tier);
    const reason = failure ?? row.reason;
    process.stderr.write(`provision: ${row.key} unavailable: ${reason}\n`);
    return [{ key: row.key, status: "weights_missing", seconds: 0, reason }];
  });
  const runnable = rows.filter(row => row.status === "runnable");
  if (runnable.length === 0) process.stdout.write("nothing runnable on this host for this backend\n");

  for (const sub of ["logs", "captures", "raw"]) await mkdir(path.join(args.workDir, sub), { recursive: true });
  const state = { commits: [], halt: null, stopRequested: false, metalRefusedLast: null };
  const onInterrupt = () => {
    if (state.stopRequested) { process.stderr.write("\nsecond interrupt: exiting now; the adapter in flight is NOT killed\n"); process.exit(130); }
    state.stopRequested = true;
    process.stderr.write("\ninterrupt: finishing the anchor in flight, then stopping (press again to exit immediately)\n");
  };
  process.on("SIGINT", onInterrupt);
  process.on("SIGTERM", onInterrupt);

  const results = [...provisioningFailures];
  // sc-22738: the consecutive-contamination discriminator, over ATTEMPTS rather than over the run.
  const contamination = { streak: 0, signature: null, processes: null };
  const summaryPath = path.join(args.workDir, `summary-${stamp()}.json`);
  const writeSummary = async () => {
    const coverage = calibrationInventory(await loadMemoryCatalog(), await readPlan(), JSON.parse(await readFile(path.join(ROOT, ANCHOR_STORE_PATH), "utf8")), await readTaskRouteEvidence());
    await writeFile(summaryPath, JSON.stringify({ campaign, backend: args.backend, inferencePin, results, commits: state.commits, rows, coverage, identityProvisioningFailures: identity ? Object.fromEntries(identity.failures) : {} }, null, 2));
  };
  await walkAnchors(runnable, {
    measure: (row) => measureAnchor(row, { args, inferencePin, campaignDir, campaignPrefix, workDir: args.workDir, state }),
    state,
    results,
    contamination,
    writeSummary,
  });
  await writeSummary();
  process.stdout.write(`\n${table(results, ["key", "status", "seconds", "reason"])}\n`);
  process.stdout.write(`\ncommits: ${state.commits.length ? state.commits.join(" ") : "none"}\nsummary: ${summaryPath}\n`);
  if (state.halt) fail(state.halt);
  // sc-22738: `artifact_unsupported` is NOT a walk failure. The walk reached the cell, ran the
  // production loader against the pinned artifact, and recorded the engine's verdict; nothing here
  // can make that cell capturable, so exiting 2 would red every campaign until an artifact owner
  // acts. It is still on every summary row and in the table above, which is where it belongs.
  const failed = results.filter(
    (result) => !["committed", "committed_exceeded", "captured", "exceeded", "artifact_unsupported"].includes(result.status),
  );
  if (failed.length > 0) process.exitCode = 2;
  const unsupported = results.filter((result) => result.status === "artifact_unsupported");
  if (unsupported.length > 0) {
    process.stdout.write(
      `\n${unsupported.length} anchor(s) were refused by the pinned production loader (${ARTIFACT_UNSUPPORTED});\n`
      + "the artifact, not the walk, is the cause — these do not fail the run:\n"
      + unsupported.map((result) => `- ${result.key}: ${result.reason}`).join("\n")
      + "\n",
    );
  }
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  main().catch((error) => {
    process.stderr.write(`${error.message}\n`);
    process.exit(1);
  });
}
