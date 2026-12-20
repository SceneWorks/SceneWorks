#!/usr/bin/env node
// Bump SceneWorks' inference pin to a commit on inference `main`, so day-to-day development tracks
// inference by SHA instead of waiting on a cut `runtime-*` release. Inference is co-developed and
// SceneWorks is its only consumer, so a formal release does not belong on the critical path between
// the two repos -- releases stay for durable/shareable snapshots (inference's cut_release.py).
//
// The pins live in the workspace Cargo.toml manifests. The root Cargo.toml also patches
// candle-core, candle-nn and the CUDA and Metal kernel crates to the vendored copies inside the
// same inference revision. Those revs must move in lockstep with the direct crates. This
// rewrites every `tag = "..."` / `rev = "..."` pin in those manifests and regenerates the lockfile.
//
// The direct `mlx-rs` pin (SceneWorks/mlx-rs, a separate repository) is intentionally left alone, but
// it must resolve to the same fork the pinned inference uses or Cargo builds two mlx-rs and the
// Array types diverge. After the bump this verifies no gen-core OR mlx-rs skew (reusing the repo's
// own check-gen-core-skew.sh) and fails loudly if the direct mlx-rs pin needs realigning.
//
//   node scripts/bump-inference.mjs                 # bump to latest inference main, update lock, verify
//   node scripts/bump-inference.mjs --dry-run       # show the target SHA, write nothing
//   node scripts/bump-inference.mjs --sha <sha40>   # pin a specific inference revision
//   node scripts/bump-inference.mjs --self-test     # exercise the pin rewrite + the facts checks
//
// `--self-test` is a MANUAL script (`npm run bump:inference:self-test`) and is meant to stay one.
// sc-17593 did wire it into `npm run check`, and sc-19758 (`8e70ce4a8`, "stop running the gate chain on
// every commit") deliberately took it back out along with the rest of the gate chain: this script only
// runs when a human bumps the pin, so paying for it on every commit bought nothing. Do not re-add it —
// run it as part of the bump. The paragraph above used to claim it ran in `npm run check`; it has not
// since that teardown.

import { execFileSync } from "node:child_process";
import { SECURITY_BACKPORT } from "./ci/zip9-source-overrides.mjs";
import { createHash } from "node:crypto";
import { existsSync, lstatSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, renameSync, rmSync, writeFileSync } from "node:fs";
import { homedir, hostname, tmpdir } from "node:os";
import { dirname, isAbsolute, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

import { isDeepStrictEqual } from "node:util";
import { validateSgaCapabilitiesExport } from "./compare-engine-capability-facts.mjs";
import { parseCargoLock } from "./inference-closure-digest.mjs";

const repoRoot = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const MANIFEST = join(repoRoot, "crates/sceneworks-worker/Cargo.toml");
const MEMORY_MANIFEST = join(repoRoot, "crates/sceneworks-memory-adapter/Cargo.toml");
const LOCKFILE = join(repoRoot, "Cargo.lock");
// Root workspace manifest: holds the Candle [patch] pins (same repo, same rev).
const ROOT_MANIFEST = join(repoRoot, "Cargo.toml");
const INFERENCE_GIT = "https://github.com/SceneWorks/inference";
// Bundle-only inference crate list (REG-5): SceneWorks depends only on runtime bundles and
// contract crates, never directly on `mlx-gen*` or `candle-gen*` family crates.
const INFERENCE_CRATES = [
  "sceneworks-gen-core",
  "sceneworks-gen-core-testkit",
  "runtime-macos",
  "runtime-cuda",
];
export const SGA_CAPABILITY_EXPORTS = Object.freeze([
  { file: "candle-cpu.json", featureSet: "candle-cpu", backend: "candle", platform: "cpu", args: ["-p", "runtime-cpu", "--bin", "sga-capabilities-export-candle", "--", "--feature-set", "candle-cpu"] },
  { file: "candle-cuda.json", featureSet: "candle-cuda", backend: "candle", platform: "cuda", args: ["-p", "runtime-cpu", "--bin", "sga-capabilities-export-candle", "--", "--feature-set", "candle-cuda"] },
  { file: "macos-mlx.json", featureSet: "macos-mlx", backend: "mlx", platform: "macos", args: ["-p", "runtime-macos", "--bin", "sga-capabilities-export-macos", "--"] },
  { file: "ios-media.json", featureSet: "ios-media", backend: "mlx", platform: "ios", args: ["-p", "runtime-ios", "--bin", "sga-capabilities-export-ios", "--"] },
  { file: "ios-llm-only.json", featureSet: "ios-llm-only", backend: "mlx", platform: "ios", args: ["--no-default-features", "-p", "runtime-ios", "--bin", "sga-capabilities-export-ios", "--"] },
]);
// Resolved through the root [patch], not direct dependencies. Every vendored package must move
// with the inference pin and have its lock entry refreshed by Cargo.
const PATCHED_CRATES = ["candle-core", "candle-nn", "candle-kernels", "candle-metal-kernels"];
// The worker stamps every catalog semantic analysis with the inference revision it was produced
// under, and `semantic_provenance_matches_linked_inference_revision` asserts that constant equals
// the Cargo pin. So it is PART of the pin, not a separate knob: a bump that leaves it behind is a
// red test (sc-14958 had to fix exactly that up after the previous bump). Moving it deliberately
// marks prior analyses stale so they re-run under the new runtime.
// Every workspace manifest that pins the inference repo is DISCOVERED, not listed. This script used
// to name the worker + root manifests explicitly, and silently missed
// `crates/sceneworks-memory-adapter/Cargo.toml` -- which carries four of its own inference deps
// (mlx-gen / runtime-macos / candle-gen / runtime-cuda) and was added long after this script. The
// result was a lockfile with TWO `sceneworks-gen-core` entries at different revisions, caught only
// downstream by `candle_kernels_patch_guard`. A hardcoded list rots every time a crate takes an
// inference dependency; discovery does not.
function inferenceManifests() {
  const found = [join(repoRoot, "Cargo.toml")].filter((path) =>
    readFileSync(path, "utf8").includes(INFERENCE_GIT),
  );
  const cratesDir = join(repoRoot, "crates");
  for (const entry of readdirSync(cratesDir, { withFileTypes: true })) {
    if (!entry.isDirectory()) continue;
    const path = join(cratesDir, entry.name, "Cargo.toml");
    let text;
    try {
      text = readFileSync(path, "utf8");
    } catch {
      continue;
    }
    if (text.includes(INFERENCE_GIT)) found.push(path);
  }
  if (!found.length) throw new Error(`no manifest pins ${INFERENCE_GIT}`);
  return found;
}


// The FLUX.2 compatibility audit's frozen end-of-window (sc-17497 / sc-17524 / sc-17606). Read, never
// rewritten: unlike the two provenance stamps above, this constant is a claim about what a BUILD
// proved, so substituting the string would fake the proof — the same reason
// config/inference-third-party-source.json is left manual.
// Relative-plus-joined rather than one absolute path because `--self-test` drives the same code over
// a fixture tree; nothing else in this script needs a second root.
const INFERENCE_CLOSURES_RELATIVE = "config/inference-provider-closures.json";
const ANCHOR_CURRENCY_ATTESTATIONS = "config/anchor-currency-attestations.json";
const INFERENCE_CLOSURES = join(repoRoot, INFERENCE_CLOSURES_RELATIVE);
const SHA_RE = /^[0-9a-f]{40}$/;

// --- pure: rewrite the inference pins to rev=<sha> (self-tested; no fs/network) ---------------

// The revision the tree is pinned at BEFORE the rewrite, read off the same lines `repin` rewrites.
// Reported as `null` (unknown) for a manifest pinned by `tag`, or one whose lines disagree, rather
// than guessed at.
function pinnedRevision(manifestText) {
  const revisions = new Set(
    manifestText
      .split("\n")
      .filter((line) => line.includes(INFERENCE_GIT))
      .map((line) => /\brev\s*=\s*"([0-9a-f]{40})"/.exec(line)?.[1])
      .filter(Boolean),
  );
  return revisions.size === 1 ? [...revisions][0] : null;
}

function repin(manifestText, sha, manifestPath = MANIFEST) {
  let inferenceLines = 0;
  let rewrote = 0;
  const out = manifestText.split("\n").map((line) => {
    // Only lines that pin the inference git repo. The direct mlx-rs pin uses another url, so it is
    // never matched here -- alignment of that pin is verified after the bump, not rewritten.
    if (!line.includes(INFERENCE_GIT)) return line;
    inferenceLines += 1;
    return line.replace(/\b(?:tag|rev)\s*=\s*"[^"]*"/, () => {
      rewrote += 1;
      return `rev = "${sha}"`;
    });
  });
  if (inferenceLines === 0) {
    throw new Error(`no inference pins found (looked for ${INFERENCE_GIT} in ${manifestPath})`);
  }
  if (rewrote !== inferenceLines) {
    throw new Error(`expected to rewrite ${inferenceLines} inference pin(s), rewrote ${rewrote}`);
  }
  return out.join("\n");
}

// Before any bump writes, require the root workspace patch to carry every vendored package.
// Cargo ignores a dependency workspace's [patch], so repinning direct crates alone is unsafe.
export function prepareInferencePatches(manifestText, sha) {
  if (sha === SECURITY_BACKPORT.engine_revision) return manifestText;
  const core = 'candle-core = { path = "vendor/zip9-candle-core" }';
  if (!manifestText.includes(core)) return manifestText;
  // The exact-revision ports must never shadow the newer producer. Keep the frozen source
  // manifest and bytes as historical evidence; only retire their effective Cargo overrides.
  const marker = '[patch."https://github.com/SceneWorks/inference"]';
  const section = manifestText.slice(manifestText.indexOf(marker)).trim();
  const expected = [marker, core,
    'candle-audio-kokoro = { path = "vendor/zip9-candle-audio-kokoro" }',
    'mlx-gen = { path = "vendor/zip9-mlx-gen" }'].join("\n");
  if (section !== expected) throw new Error("review changed inference security overrides before advancing the pin");
  const comment = manifestText.indexOf('# Exact 91ff leaf source');
  const retired = `${manifestText.slice(0, comment >= 0 ? comment : manifestText.indexOf(marker)).trimEnd()}\n`;
  return retired.replace(core,
    `candle-core = { git = "${INFERENCE_GIT}", rev = "${sha}" }`)
    .replace(/# inference revision; candle-core is an explicit exact-revision leaf security backport, recorded in\n# vendor\/zip9-source-overrides.json\. The source guard refuses missing, upstream or skewed sources\./,
      "# inference revision. The retired exact-revision security ports remain preserved as historical\n# source evidence in vendor/zip9-source-overrides.json; they are no longer Cargo overrides.");
}

const CANDLE_PATCH_HEADER = '[patch."https://github.com/huggingface/candle"]';

function candlePatchLines(manifestText) {
  const lines = manifestText.split("\n");
  const afterMarker = lines.findIndex((line) => line.trim() === CANDLE_PATCH_HEADER);
  const section = [];
  for (let i = afterMarker + 1; afterMarker >= 0 && i < lines.length; i += 1) {
    if (lines[i].trim().startsWith("[")) break;
    section.push(lines[i]);
  }
  return section;
}

function verifyCandlePatches(manifestText, sha, crates = PATCHED_CRATES) {
  const section = candlePatchLines(manifestText);
  for (const crate of crates) {
    const matches = section.filter((line) =>
      new RegExp(`^${crate}\\s*=`).test(line.trim()));
    if (crate === "candle-nn" && sha === SECURITY_BACKPORT.engine_revision && matches.length === 0) {
      continue;
    }
    const historicalCore = crate === "candle-core" && sha === SECURITY_BACKPORT.engine_revision &&
      matches[0]?.trim() === 'candle-core = { path = "vendor/zip9-candle-core" }';
    if (matches.length !== 1 || (!historicalCore && (
        !matches[0].includes(`git = "${INFERENCE_GIT}"`) ||
        !matches[0].includes(`rev = "${sha}"`)))) {
      throw new Error(`root Candle [patch] must pin exactly one ${crate} at inference ${sha}`);
    }
  }
}

// Cargo ignores a dependency workspace's patches. Mirror the typed projection fork only when
// the target producer vendors it. Repin has already updated any existing app entry to sha.
export function prepareCandleNnPatch(manifestText, producerManifest, sha) {
  const declaresNn = (line) => /^\s*(?:candle-nn|"candle-nn"|'candle-nn')\s*[.=]/.test(line);
  const producerEntries = candlePatchLines(producerManifest).filter(declaresNn);
  const vendorEntry = /^\s*candle-nn\s*=\s*\{\s*path\s*=\s*"crates\/media\/candle-gen\/vendor\/candle-nn"\s*\}\s*(?:#.*)?$/;
  if (producerEntries.length > 1 || producerEntries.some((entry) => !vendorEntry.test(entry))) {
    throw new Error("unrecognized inference candle-nn patch; expected the vendored Candle NN path");
  }
  const producerUsesFork = producerEntries.length === 1;
  const appHasPatch = candlePatchLines(manifestText).some(declaresNn);
  if (appHasPatch) verifyCandlePatches(manifestText, sha, ["candle-nn"]);
  if (producerUsesFork === appHasPatch) return manifestText;

  const lines = manifestText.split("\n");
  const header = lines.findIndex((line) => line.trim() === CANDLE_PATCH_HEADER);
  if (header < 0) throw new Error("missing root Candle [patch]");
  if (producerUsesFork) {
    lines.splice(header + 1, 0, `candle-nn = { git = "${INFERENCE_GIT}", rev = "${sha}" }`);
  } else {
    const entry = lines.findIndex((line, index) => index > header && declaresNn(line));
    lines.splice(entry, 1);
  }
  return lines.join("\n");
}

// Cargo can resolve an upstream package while recording the requested patch as unused.
function candleNnResolutionMatches(manifestText, lockText, sha) {
  if (!candlePatchLines(manifestText).some((line) => /^\s*candle-nn\s*=/.test(line))) return true;
  const packages = parseCargoLock(lockText).byName.get("candle-nn") ?? [];
  return packages.length === 1 && packages[0].source === `git+${INFERENCE_GIT}?rev=${sha}#${sha}`;
}

export function verifyCandleNnResolution(manifestText, lockText, sha) {
  if (!candleNnResolutionMatches(manifestText, lockText, sha)) {
    throw new Error(`expected exactly one resolved candle-nn from inference at ${sha}`);
  }
}

// --- git / cargo orchestration ----------------------------------------------------------------

function latestInferenceSha() {
  const out = execFileSync("git", ["ls-remote", INFERENCE_GIT, "HEAD"], { encoding: "utf8" });
  const sha = (out.split(/\s+/)[0] || "").trim();
  if (!SHA_RE.test(sha)) throw new Error(`git ls-remote returned no SHA: ${out.trim()}`);
  return sha;
}

function packageSpecsForUpdate(crate, sha, lockText = readFileSync(LOCKFILE, "utf8")) {
  const packages = lockText
    .split("[[package]]")
    .slice(1)
    .map((block) => ({
      name: block.match(/\nname = "([^"]+)"/)?.[1],
      version: block.match(/\nversion = "([^"]+)"/)?.[1],
      source: block.match(/\nsource = "([^"]+)"/)?.[1],
    }))
    .filter(({ name, source }) => name === crate && source?.includes(INFERENCE_GIT));
  // A newly introduced direct dependency has no old lock entry for `cargo update -p`.
  // Updating the existing inference packages resolves the new manifest edge too.
  if (packages.length === 0) return [];
  if (packages.length === 1) return [crate];

  const stale = packages.filter(({ source }) => !source.includes(`?rev=${sha}#`));
  if (stale.length === 0) return [crate];
  return stale.map(({ name, version, source }) => {
    const sourceWithoutCommit = source.slice(0, source.lastIndexOf("#"));
    return `${sourceWithoutCommit}#${name}@${version}`;
  });
}

function lockHasStaleInferenceRevision(sha, lockText = readFileSync(LOCKFILE, "utf8")) {
  return lockText
    .split("\n")
    .some(
      (line) =>
        line.includes(`source = "git+${INFERENCE_GIT}?rev=`) &&
        !line.includes(`?rev=${sha}#`),
    );
}

/**
 * Every inference package a manifest names directly (`<name> = { git = INFERENCE_GIT, ... }`).
 * sc-26691: inference sc-27252 split gen-core into sibling crates (`sceneworks-gen-core-iris`,
 * `-checkpoint`, `-h3`, ...) that SceneWorks crates now depend on directly. Each must have its lock
 * entry refreshed with the pin, and the hand-written INFERENCE_CRATES list would rot the moment the
 * next sibling is taken. Pure over manifest texts so the self-test drives it.
 */
export function directInferenceCrates(manifestTexts) {
  const names = new Set();
  const dep = /^\s*([A-Za-z0-9_-]+)\s*=\s*\{[^}]*\bgit\s*=\s*"([^"]+)"/;
  for (const text of manifestTexts) {
    for (const line of text.split("\n")) {
      const match = dep.exec(line);
      if (match && match[2] === INFERENCE_GIT && !PATCHED_CRATES.includes(match[1])) {
        names.add(match[1]);
      }
    }
  }
  return [...names].sort();
}

function inferenceUpdateCrates() {
  const discovered = directInferenceCrates(
    inferenceManifests().map((path) => readFileSync(path, "utf8")),
  );
  return [...new Set([...INFERENCE_CRATES, ...discovered])];
}

function cargoUpdate(sha) {
  const packages = [...new Set([...inferenceUpdateCrates(), ...PATCHED_CRATES])];
  const spec = packages.flatMap((crate) =>
    packageSpecsForUpdate(crate, sha).flatMap((packageSpec) => ["-p", packageSpec]),
  );
  console.log(`$ cargo update ${spec.join(" ")}`);
  execFileSync("cargo", ["update", ...spec], { cwd: repoRoot, stdio: "inherit" });
}

function verifyCargoLockCurrent(root = repoRoot, run = execFileSync) {
  console.log("$ cargo metadata --locked --format-version 1");
  run("cargo", ["metadata", "--locked", "--format-version", "1"], {
    cwd: root,
    // Keep the successful metadata document out of the operator log, but preserve Cargo's
    // actionable error when the manifest and lockfile disagree.
    stdio: ["ignore", "ignore", "inherit"],
  });
}

export function reconcileCargoLock(
  sha,
  manifestsAlreadyPinned,
  {
    rootManifest = "",
    readLock = () => readFileSync(LOCKFILE, "utf8"),
    update = cargoUpdate,
    verify = verifyCargoLockCurrent,
  } = {},
) {
  // `cargo update -p` is not a byte-idempotent verifier when Cargo.lock already contains duplicate
  // registry versions. Cargo can alternate which locked `windows-sys` / `proc-macro-crate` package
  // an unchanged dependency edge names even though it reports "Locking 0 packages". Only invoke
  // the mutating command for a real manifest transition or a stale inference source. Once the
  // target revision is present everywhere, `cargo metadata --locked` is the non-mutating proof that
  // the checked-in lock still satisfies the manifests.
  if (manifestsAlreadyPinned) {
    const lock = readLock();
    if (!lockHasStaleInferenceRevision(sha, lock) && candleNnResolutionMatches(rootManifest, lock, sha)) {
      verify();
      return "verified";
    }
  }
  update(sha);
  return "updated";
}

function cargoManifestsAlreadyPinned(entries) {
  const cargoManifests = entries.filter(({ updatesCargoLock }) => updatesCargoLock);
  if (cargoManifests.length === 0) {
    throw new Error("no Cargo manifest inputs were provided for lockfile reconciliation");
  }
  return cargoManifests.every(({ current, bumped }) => current === bumped);
}

function distinctResolutions(crate) {
  // One `cargo tree` over both platform bundles (--target all), so macOS + CUDA resolutions are
  // visible even off-macOS -- the same data source check-gen-core-skew.sh uses.
  const tree = execFileSync(
    "cargo",
    [
      "tree",
      "-p",
      "sceneworks-worker",
      "--features",
      "backend-candle",
      "--target",
      "all",
      "--locked",
      "--prefix",
      "none",
    ],
    { cwd: repoRoot, encoding: "utf8" },
  );
  return new Set(
    tree
      .split("\n")
      .map((l) => l.replace(/\s*\(\*\)\s*$/, "").trim())
      .filter((l) => l.includes(crate)),
  );
}

// The source/license record carries machine-derived inventory identities and historical human
// classification notes. Verify the derivation's integrity against the actual scanned inventories;
// classification findings and older pin/population mentions in human prose remain advisory under
// sc-19751. Never turn historical review currency into a pin gate or fabricate a new human review.
export function verifyLicenseAudit(io = {}) {
  const {
    report = () =>
      execFileSync("node", ["scripts/check-license-coverage.mjs"], {
        cwd: repoRoot,
        stdio: "inherit",
      }),
    derive = deriveAuditFacts,
    readAudit = () => JSON.parse(readFileSync(AUDIT_PATH, "utf8")),
    log = console.log,
  } = io;
  log("$ node scripts/check-license-coverage.mjs");
  report();
  // The report cannot be the proof that the derivation worked. It is deliberately non-fatal
  // (sc-19751), and treating its exit code as the signal is exactly how the restamp broke: the old
  // body caught a rejection that stopped happening, so a stale audit sailed through here silently.
  // Grade the written record against the checker's own derived facts instead.
  //
  // This grades the DERIVATION, not the licensing worklist — an open compliance item is still just a
  // printed finding. Only a field the deriver failed to write refuses, and it names which, which is
  // what the message below always claimed to do.
  const derived = derive();
  const audit = readAudit();
  const drift = [
    ["auditDigest", audit.auditDigest, derived.auditDigest],
    [
      "provenanceScan.matchedFiles",
      audit.provenanceScan?.matchedFiles,
      derived.provenanceMatchedFiles,
    ],
    [
      "provenanceScan.populationSha256",
      audit.provenanceScan?.populationSha256,
      derived.provenancePopulationSha256,
    ],
    ["crateCoverage.cratePrefixes", audit.crateCoverage?.cratePrefixes, derived.cratePrefixes],
    [
      "crateCoverage.cratePopulationSha256",
      audit.crateCoverage?.cratePopulationSha256,
      derived.cratePopulationSha256,
    ],
  ].filter(([, written, computed]) => written !== computed);
  if (drift.length > 0) {
    throw new Error(
      "the inference source/license audit is STILL stale after deriveLicenseAudit() ran. That is a " +
        "bug in the derivation rather than work for you: the checker grades a field the deriver does " +
        "not write.\n" +
        drift
          .map(([field, written, computed]) => `  ${field}: wrote ${written}, checker computes ${computed}`)
          .join("\n"),
    );
  }
  if (!Array.isArray(derived.auditSummaryErrors)) {
    throw new Error(
      "the license checker did not return auditSummaryErrors; the bump cannot verify the human audit summary.",
    );
  }
  if (derived.auditSummaryErrors.length > 0) {
    log(
      "bump-inference: advisory — the source/license audit human _comment retains historical " +
        "pin/population context. Machine inventory integrity was verified; no new human review " +
        "is claimed and historical prose was not rewritten.\n" +
        derived.auditSummaryErrors.map((error) => `  ${error}`).join("\n"),
    );
  }
}

// ---------------------------------------------------------------------------
// Derivation (sc-19758)
//
// Bumping a pin used to be eleven steps and three aborts. Every abort told a human to run a script
// this one could have run itself, and one of them made a human transcribe a hash the tool had just
// computed. A gate whose remedy is entirely mechanical is not review; it is a chore with an error
// message. These derive instead, and the existing verifiers below them now grade the derivation.
//
// The enabler: SceneWorks/inference is PUBLIC, so a shallow fetch of the pinned revision costs
// seconds and needs no token. parity-digests in check.yml already leaned on that; the bump does
// too, instead of demanding the caller produce a clone by hand.
// ---------------------------------------------------------------------------

/**
 * Run `use` with a local inference checkout at `sha` — the caller's `--repo`, else a temporary
 * checkout populated from the persistent exact-revision source cache. The checkout is removed
 * as soon as `use` returns or throws. The bump used to leave that
 * clone behind on every run: 19 of them held 63 GB of the dev Mac's disk on 2026-09-16. A caller's
 * `--repo` is never removed.
 */
export function withInferenceCheckout(
  sha,
  explicitRepo,
  use,
  { fetch = shallowFetchInference } = {},
) {
  if (explicitRepo) {
    console.log(`bump-inference: using inference checkout ${explicitRepo}`);
    return use(explicitRepo);
  }
  const dir = mkdtempSync(join(tmpdir(), "bump-inference-"));
  try {
    fetch(sha, dir);
    return use(dir);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
}

/**
 * Run `use` with a working tree that holds exactly `sha`: `repo` itself when it is checked out there
 * with no change to a tracked or untracked file, else a detached worktree of it that is removed
 * afterwards. Cargo builds whatever is on disk, so a step that RUNS inference code (the capability
 * exports) must not run in a `--repo` standing on another commit or carrying local edits.
 */
export function withRevisionWorktree(repo, sha, use) {
  const git = (...args) =>
    execFileSync("git", ["-C", repo, ...args], { encoding: "utf8", stdio: ["ignore", "pipe", "pipe"] }).trim();
  if (git("rev-parse", "HEAD") === sha && git("status", "--porcelain") === "") return use(repo);
  console.log(`bump-inference: ${repo} is not a clean checkout of ${sha.slice(0, 12)}…; using a temporary worktree`);
  const parent = mkdtempSync(join(tmpdir(), "bump-inference-worktree-"));
  const dir = join(parent, "inference");
  try {
    git("worktree", "add", "--detach", "--quiet", dir, sha);
    return use(dir);
  } finally {
    rmSync(parent, { recursive: true, force: true });
    git("worktree", "prune");
  }
}

/** Use the existing managed host cache when provisioned, otherwise the OS/user cache. */
function inferenceSnapshotCacheRoot() {
  const managed = process.env.DEV_HOST_ROOT;
  if (managed) {
    if (!isAbsolute(managed) || !existsSync(join(managed, ".dev-host-root"))) {
      throw new Error("DEV_HOST_ROOT is not an initialized managed host root");
    }
    const host = (process.platform === "darwin"
      ? execFileSync("scutil", ["--get", "LocalHostName"], { encoding: "utf8" }).trim()
      : hostname()).replace(/[^A-Za-z0-9._-]/g, "_");
    const hostRoot = join(managed, "hosts", host);
    if (!existsSync(hostRoot)) throw new Error(`managed host directory does not exist: ${hostRoot}`);
    return join(hostRoot, "cache", "sceneworks", "inference-pin-snapshots");
  }
  const configured = process.env.XDG_CACHE_HOME || (process.platform === "win32" ? process.env.LOCALAPPDATA : undefined);
  const root = configured && isAbsolute(configured) ? configured : (process.platform === "win32"
    ? join(homedir(), "AppData", "Local") // dev-host: allow-path OS cache fallback without DEV_HOST_ROOT
    : process.platform === "darwin" ? join(homedir(), "Library", "Caches") : join(homedir(), ".cache")); // dev-host: allow-path OS cache fallback without DEV_HOST_ROOT
  return join(root, "sceneworks", "inference-pin-snapshots");
}

function snapshotGit(repo, ...args) {
  return execFileSync("git", ["-C", repo, ...args], {
    encoding: "utf8", stdio: ["ignore", "pipe", "pipe"],
  }).trim();
}

/** A bare store owns exact immutable refs. No worktree or derived digest is cached. */
function openInferenceSnapshotCache(cacheRoot, origin) {
  mkdirSync(cacheRoot, { recursive: true, mode: 0o700 });
  const repo = join(cacheRoot, "inference.git");
  if (!existsSync(repo)) {
    const stage = mkdtempSync(join(cacheRoot, "initializing-"));
    try {
      snapshotGit(stage, "init", "--bare", "--quiet");
      snapshotGit(stage, "remote", "add", "origin", origin);
      try {
        renameSync(stage, repo);
      } catch (error) {
        // Another bump may have atomically published its initialized store first.
        if (!existsSync(repo)) throw error;
      }
    } finally {
      rmSync(stage, { recursive: true, force: true });
    }
  }
  if (snapshotGit(repo, "rev-parse", "--is-bare-repository") !== "true" ||
      snapshotGit(repo, "config", "--get", "remote.origin.url") !== origin) {
    throw new Error(`inference source cache has the wrong repository or origin: ${repo}`);
  }
  return repo;
}

function verifySnapshotRef(repo, ref, sha) {
  let resolved;
  try {
    resolved = snapshotGit(repo, "rev-parse", "--verify", "--quiet", ref);
  } catch (error) {
    if (error.status === 1) return false;
    throw error;
  }
  if (resolved !== sha || snapshotGit(repo, "cat-file", "-t", sha) !== "commit") {
    throw new Error(`inference source cache ref ${ref} does not identify commit ${sha}`);
  }
  // The commit's tree must be available for the digest derivation. All requested blobs
  // are then read by the existing closure and source-audit code.
  snapshotGit(repo, "cat-file", "-e", `${sha}^{tree}`);
  return true;
}

/** Fetch one exact source revision, reusing a verified local Git object cache across bumps. */
export function fetchInferenceSnapshot(repo, sha, {
  cacheRoot = inferenceSnapshotCacheRoot(),
  origin = INFERENCE_GIT,
} = {}) {
  if (!/^[0-9a-f]{40}$/.test(sha)) throw new Error(`invalid exact inference revision: ${sha}`);
  const cache = openInferenceSnapshotCache(cacheRoot, origin);
  const ref = `refs/sceneworks-pin-cache/${sha}`;
  if (verifySnapshotRef(cache, ref, sha)) {
    console.log(`bump-inference: using cached inference ${sha.slice(0, 12)}…`);
  } else {
    console.log(`bump-inference: fetching inference ${sha.slice(0, 12)}… into persistent source cache`);
    // A concurrent fetch can hold Git's lock or change the shallow file between the
    // read and commit. Retry the exact fetch; never remove another process's lock.
    for (let attempt = 0; ; attempt += 1) {
      if (verifySnapshotRef(cache, ref, sha)) break;
      try {
        snapshotGit(cache, "fetch", "--quiet", "--depth=1", "--no-tags",
          "--update-shallow", "--no-write-fetch-head", "origin", `${sha}:${ref}`);
        break;
      } catch (error) {
        const detail = String(error.stderr || error.message);
        if (attempt >= 59 || !/shallow\.lock|shallow file has changed since we read it|cannot lock ref|another git process/i.test(detail)) {
          throw new Error(`could not fetch exact inference revision ${sha}: ${detail}`, { cause: error });
        }
        Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0, 1000);
      }
    }
    if (!verifySnapshotRef(cache, ref, sha)) throw new Error(`fetch did not verify inference revision ${sha}`);
  }
  // The temporary repository is self-contained. A subsequent cache cleanup cannot
  // invalidate an active checkout (unlike Git alternates or a linked worktree).
  snapshotGit(repo, "fetch", "--quiet", "--depth=1", "--no-tags", "--update-shallow", cache, ref);
  if (snapshotGit(repo, "rev-parse", "FETCH_HEAD^{commit}") !== sha) {
    throw new Error(`local inference fetch did not resolve ${sha}`);
  }
}

function shallowFetchInference(sha, dir) {
  snapshotGit(dir, "init", "--quiet");
  snapshotGit(dir, "remote", "add", "origin", INFERENCE_GIT);
  fetchInferenceSnapshot(dir, sha);
  snapshotGit(dir, "checkout", "--quiet", "--detach", sha);
}

/** Re-derive the per-provider closure digests and every captured digest keyed to them. */
function deriveInferenceClosures(sha, repo, cacheMissingRevisions) {
  // `--revision` is passed explicitly and deliberately. It DEFAULTS to the pin currently on disk,
  // which during a bump is the old one, so omitting it re-derives the revision being replaced and
  // prints a cheerful "wrote … at <old sha>". That silent-wrong-answer cost a debugging round the
  // first time this sequence was done by hand.
  console.log("$ node scripts/inference-closure-digest.mjs --write");
  execFileSync(
    "node",
    ["scripts/inference-closure-digest.mjs", "--repo", repo, "--revision", sha, "--write"],
    { cwd: repoRoot, stdio: "inherit" },
  );

  // The per-model ANCHOR loader closures (sc-22511) are derived at the pin too. Re-deriving them on
  // a bump is expected to produce NO digest change in the ordinary case — the unit contains no
  // revision — and the run exists precisely so that the case where it DOES change (the bump moved
  // the model's own loader source) shows up in the diff as the staleness it is.
  console.log("$ node scripts/anchor-loader-closure.mjs --write");
  execFileSync(
    "node",
    ["scripts/anchor-loader-closure.mjs", "--repo", repo, "--revision", sha, "--write"],
    { cwd: repoRoot, stdio: "inherit" },
  );

  // The backfill re-derives each CAPTURED record at the revision it was captured at, so it needs
  // every one of those present — not just the pin. A shallow fetch of the pin alone dies with
  // "unknown revision" on the first historical one. `--revisions` reports exactly which, computed
  // from the same workload the backfill itself walks, so the two cannot drift apart.
  const revisions = execFileSync("node", ["scripts/backfill-closure-digests.mjs", "--revisions"], {
    cwd: repoRoot,
    encoding: "utf8",
  })
    .split("\n")
    .map((line) => line.trim())
    .filter(Boolean);
  if (revisions.length > 0) {
    console.log(`bump-inference: resolving ${revisions.length} captured revision(s) for the backfill`);
    for (const rev of revisions) {
      try {
        // A supplied checkout may already contain the captured commit. Avoid a network
        // fetch for each historical record when the backfill can read it locally.
        execFileSync("git", ["-C", repo, "cat-file", "-e", `${rev}^{commit}`], { stdio: "pipe" });
        continue;
      } catch {
        // Fetch only revisions absent from the supplied checkout.
      }
      if (cacheMissingRevisions) {
        fetchInferenceSnapshot(repo, rev);
      } else {
        try {
          execFileSync("git", ["-C", repo, "fetch", "-q", "--depth=1", "origin", rev], { stdio: "pipe" });
        } catch {
          // Preserve the supplied checkout's origin behavior. The backfill refuses an
          // exact revision it cannot resolve in that checkout.
        }
      }
    }
  }
  console.log("$ node scripts/backfill-closure-digests.mjs --write");
  execFileSync("node", ["scripts/backfill-closure-digests.mjs", "--repo", repo, "--write"], {
    cwd: repoRoot,
    stdio: "inherit",
  });
}

const AUDIT_PATH = join(repoRoot, "config/inference-third-party-source.json");

/**
 * The facts check-license-coverage.mjs derives from the two inventories and the audit record itself.
 *
 * Read from its `--derive-json` mode rather than scraped out of its report. The report is non-fatal by
 * design (sc-19751), so there is no thrown error to read a computed value out of — which is precisely
 * how the restamp below silently stopped firing: the old code took the digest from
 * `execFileSync`'s rejection, the rejection stopped happening, and the audit shipped describing the
 * previous revision. A derived value belongs in structured output.
 */
function deriveAuditFacts() {
  return JSON.parse(
    execFileSync("node", ["scripts/check-license-coverage.mjs", "--derive-json"], {
      cwd: repoRoot,
      encoding: "utf8",
    }),
  );
}

/**
 * The audit record a pin bump owes: the new revisions plus every population fact the checker grades.
 *
 * Pure, so `--self-test` drives it without a checkout. `matchedFiles` and `cratePrefixes` are the two
 * fields nothing used to write — the checker grades both ("ported-source population count changed",
 * "crate-prefix population count changed") and the deriver skipped both, so a bump that added or
 * removed a ported file or a crate left the audit asserting the previous population.
 */
export function restampAuditRecord(audit, sha, derived) {
  return {
    ...audit,
    inferenceRevision: sha,
    provenanceScan: {
      ...audit.provenanceScan,
      revision: sha,
      matchedFiles: derived.provenanceMatchedFiles,
      populationSha256: derived.provenancePopulationSha256,
    },
    crateCoverage: {
      ...audit.crateCoverage,
      revision: sha,
      cratePrefixes: derived.cratePrefixes,
      cratePopulationSha256: derived.cratePopulationSha256,
    },
  };
}

/** Re-scan the ported/embedded source inventory and restamp the audit for the new revision. */
export function deriveLicenseAudit(sha, repo, io = {}) {
  const {
    scan = (...args) =>
      execFileSync("node", ["scripts/scan-inference-provenance.mjs", "--repo", repo, ...args], {
        cwd: repoRoot,
        encoding: "utf8",
      }),
    derive = deriveAuditFacts,
    readAudit = () => JSON.parse(readFileSync(AUDIT_PATH, "utf8")),
    writeAudit = (record) => writeFileSync(AUDIT_PATH, `${JSON.stringify(record, null, 2)}\n`),
    log = console.log,
  } = io;

  log("$ node scripts/scan-inference-provenance.mjs --write (paths + crates)");
  scan("--write", "config/inference-provenance-candidates.tsv");
  scan("--write-crates", "config/inference-crate-prefixes.txt");

  // Pass 1 writes the population facts, which are pure functions of the two inventories just written.
  const record = restampAuditRecord(readAudit(), sha, derive());
  writeAudit(record);
  // Pass 2 takes the digest, and must run AFTER pass 1 has landed: both population blocks are inside
  // the canonical payload, so sealing first would seal the pre-scan population.
  record.auditDigest = derive().auditDigest;
  writeAudit(record);
  log(
    `bump-inference: restamped auditDigest -> ${record.auditDigest.slice(0, 12)}… ` +
      `(${record.provenanceScan.matchedFiles} ported paths, ${record.crateCoverage.cratePrefixes} crates)`,
  );

  // What a human still owes is READING it, which no script can do. The licensing-relevant signal is
  // an added/removed path or a changed ported-source marker; rows whose git_blob_sha1 moved with an
  // unrelated edit are not.
  log(
    "bump-inference: third-party source audit restamped. Review the diff of\n" +
      "  config/inference-provenance-candidates.tsv — added/removed paths and changed markers are\n" +
      "  the signal; rows differing only in git_blob_sha1 are not.",
  );
}

/**
 * Hardware-free `sga.capabilities/2` exports need no second-OS lane (SW-6983 / REG-3 / M8).
 */
function reportCrossLaneWork() {
  // All five `config/engine-capabilities/sga/*.json` exports are hardware-free and pin-free.
}

/**
 * Report historical attestation revisions without demanding renewal. A later pin does not
 * invalidate the original review or measurement, even when a shared loader closure changes.
 * Currency is advisory in CI as well as at runtime (sc-23692).
 */
function staleCurrencyAttestations(config, sha) {
  return (config?.attestations ?? [])
    .filter((entry) => entry?.attestedRevision && entry.attestedRevision !== sha)
    .map((entry) => [entry.anchorId, entry.attestedRevision]);
}

function reportStaleCurrencyAttestations(sha) {
  let config;
  try {
    config = JSON.parse(readFileSync(join(repoRoot, ANCHOR_CURRENCY_ATTESTATIONS), "utf8"));
  } catch {
    /* absent or unparsable is the anchor tooling's business, not this preview's */
    return;
  }
  const stale = staleCurrencyAttestations(config, sha);
  if (stale.length === 0) return;
  console.log(
    `bump-inference: ${stale.length} memory-anchor currency attestation(s) key to a revision this ` +
      "pin moves past (advisory only) —",
  );
  for (const [anchorId, at] of stale) {
    console.log(`    ${anchorId}  (attested at ${at.slice(0, 12)}…)`);
  }
  console.log(
    [
      "  Advisory only: these attestations retain their original revision and justification.",
      "  A pin or closure change does not block CI or require attestation renewal or remeasurement.",
      "  Assess specific loading-behaviour changes separately; preserve existing measurements.",
    ].join("\n"),
  );
}

/**
 * Export every `sga.capabilities/2` profile from an inference checkout into a fresh scratch
 * directory using its hardware-free `sga-capabilities-export-*` CLIs, and validate each one. Writes
 * nothing in the SceneWorks tree, so a bump stages the exports BEFORE it rewrites a manifest or the
 * lockfile: a missing export binary (or a host that cannot build one) stops the bump with the tree
 * untouched instead of half-applied. The caller owns `staged.dir` (see `discardStagedSgaExports`).
 */
export function stageSgaCapabilityExports(repo, io = {}) {
  const {
    exportProfile = (entry, outPath) => {
      execFileSync("cargo", ["run", "--locked", ...entry.args, "--out", outPath], {
        cwd: repo,
        encoding: "utf8",
      });
    },
  } = io;
  const dir = mkdtempSync(join(tmpdir(), "bump-inference-sga-"));
  try {
    const files = SGA_CAPABILITY_EXPORTS.map((entry) => {
      const freshPath = join(dir, entry.file);
      exportProfile(entry, freshPath);
      const raw = readFileSync(freshPath, "utf8");
      const doc = validateSgaCapabilitiesExport(JSON.parse(raw), freshPath);
      if (doc.feature_set !== entry.featureSet || doc.backend !== entry.backend || doc.platform !== entry.platform) {
        throw new Error(`bump-inference: capability profile mismatch in ${freshPath}`);
      }
      return { file: entry.file, raw, doc };
    });
    return { dir, files };
  } catch (error) {
    rmSync(dir, { recursive: true, force: true });
    throw error;
  }
}

/**
 * Windows cannot build Apple exporters. Accept the inference CI's real native exports instead,
 * checking their exact commit/tree and every file hash before the normal staging/apply workflow.
 * Download the two sga-capabilities artifacts from the exact source run into candle/ and mlx/.
 */
export function stageVerifiedSgaCapabilityArtifacts(repo, sha, root) {
  if (!SHA_RE.test(sha)) throw new Error("bump-inference: capability source must be an exact SHA");
  const tree = execFileSync("git", ["-C", repo, "rev-parse", `${sha}^{tree}`], { encoding: "utf8" }).trim();
  const requireDirectory = (path) => {
    const stat = lstatSync(path);
    if (!stat.isDirectory() || stat.isSymbolicLink()) {
      throw new Error(`bump-inference: capability artifact directory must be a real directory: ${path}`);
    }
  };
  const readFile = (path) => {
    const stat = lstatSync(path);
    if (!stat.isFile() || stat.isSymbolicLink()) {
      throw new Error(`bump-inference: capability artifact must be a regular file: ${path}`);
    }
    return readFileSync(path);
  };
  requireDirectory(root);
  const files = new Map();
  for (const backend of ["candle", "mlx"]) {
    const dir = join(root, backend);
    requireDirectory(dir);
    const provenance = JSON.parse(readFile(join(dir, "provenance.json")).toString("utf8"));
    if (provenance.commit !== sha || provenance.tree !== tree) {
      throw new Error(`bump-inference: ${backend} capability provenance does not match ${sha} and its source tree`);
    }
    if (![provenance.rustc, provenance.cargo].every((value) => typeof value === "string" && value.trim())) {
      throw new Error(`bump-inference: ${backend} capability provenance is missing compiler identity`);
    }
    const expected = SGA_CAPABILITY_EXPORTS.filter((entry) =>
      backend === "mlx" ? entry.backend === "mlx" : entry.backend === "candle");
    if (!isDeepStrictEqual(Object.keys(provenance.sha256 ?? {}).sort(), expected.map((entry) => entry.file).sort())) {
      throw new Error(`bump-inference: ${backend} capability provenance has an incomplete file set`);
    }
    for (const entry of expected) {
      const raw = readFile(join(dir, entry.file));
      if (createHash("sha256").update(raw).digest("hex") !== provenance.sha256[entry.file]) {
        throw new Error(`bump-inference: capability artifact hash mismatch: ${entry.file}`);
      }
      files.set(entry.file, raw);
    }
  }
  return stageSgaCapabilityExports(repo, {
    exportProfile: (entry, outPath) => writeFileSync(outPath, files.get(entry.file)),
  });
}

export function discardStagedSgaExports(staged) {
  if (staged?.dir) rmSync(staged.dir, { recursive: true, force: true });
}

/**
 * Write staged exports into `config/engine-capabilities/sga/`, touching ONLY files whose semantic
 * `sga.capabilities/2` payload changed (`M8`: pin-only bumps produce zero churn).
 */
export function applySgaCapabilityExports(staged, root = repoRoot, io = {}) {
  const { log = console.log } = io;
  const sgaDir = join(root, "config/engine-capabilities/sga");
  mkdirSync(sgaDir, { recursive: true });
  const changed = [];
  for (const { file, raw, doc } of staged.files) {
    const targetPath = join(sgaDir, file);
    let identical = false;
    try {
      const committed = validateSgaCapabilitiesExport(
        JSON.parse(readFileSync(targetPath, "utf8")),
        targetPath,
      );
      identical = isDeepStrictEqual(committed, doc);
    } catch {
      identical = false;
    }
    if (!identical) {
      writeFileSync(targetPath, raw.endsWith("\n") ? raw : `${raw}\n`);
      changed.push(file);
    }
  }
  if (root === repoRoot) {
    log(
      changed.length === 0
        ? "bump-inference: sga.capabilities/2 exports semantically unchanged (zero artifact churn)"
        : `bump-inference: updated sga.capabilities/2 exports: ${changed.join(", ")}`,
    );
  }
  return changed;
}

/** Stage then apply in one step (used by the self-test and any caller with nothing to protect). */
export function syncSgaCapabilityExports(repo, root = repoRoot, io = {}) {
  const staged = stageSgaCapabilityExports(repo, io);
  try {
    return applySgaCapabilityExports(staged, root, io);
  } finally {
    discardStagedSgaExports(staged);
  }
}

/**
 * Verify all five canonical `sga.capabilities/2` exports exist, carry no pin stamps (`M8`),
 * and that no retired legacy `capabilities.{mlx,candle}.json` dump files remain (`REG-3`).
 */
export function verifyEngineCapabilityFacts(sha, root = repoRoot) {
  const dir = join(root, "config/engine-capabilities");
  const sgaDir = join(dir, "sga");
  const retired = [
    "capabilities.mlx.json",
    "capabilities.candle.json",
    "audio/capabilities.candle.json",
    "runtime/capabilities.mlx.json",
    "runtime/capabilities.candle.json",
  ];
  for (const rel of retired) {
    let exists = false;
    try {
      readFileSync(join(dir, rel), "utf8");
      exists = true;
    } catch {
      exists = false;
    }
    if (exists) {
      throw new Error(
        `retired legacy capability dump config/engine-capabilities/${rel} must not remain; ` +
          "only config/engine-capabilities/sga/*.json (sga.capabilities/2) is permitted.",
      );
    }
  }

  for (const entry of SGA_CAPABILITY_EXPORTS) {
    const filePath = join(sgaDir, entry.file);
    let doc;
    try {
      doc = JSON.parse(readFileSync(filePath, "utf8"));
    } catch (error) {
      throw new Error(
        `missing or unreadable sga.capabilities/2 export config/engine-capabilities/sga/${entry.file} ` +
          `(${error?.message ?? error}). Regenerate with inference's hardware-free sga-capabilities-export-* CLI.`,
      );
    }
    if (doc?.schema_version !== "sga.capabilities/2") {
      throw new Error(
        `config/engine-capabilities/sga/${entry.file} must declare schema_version "sga.capabilities/2", ` +
          `got ${JSON.stringify(doc?.schema_version)}`,
      );
    }
    if ("generatedFrom" in doc || "inferenceRevision" in doc) {
      throw new Error(
        `config/engine-capabilities/sga/${entry.file} must be pin-free (M8): remove generatedFrom/inferenceRevision`,
      );
    }
    if (
      doc.feature_set !== entry.featureSet ||
      doc.backend !== entry.backend ||
      doc.platform !== entry.platform
    ) {
      throw new Error(
        `config/engine-capabilities/sga/${entry.file} header mismatch: expected ` +
          `${entry.featureSet}/${entry.backend}/${entry.platform}, got ` +
          `${doc.feature_set}/${doc.backend}/${doc.platform}`,
      );
    }
    if (!doc.routes || typeof doc.routes !== "object" || Array.isArray(doc.routes)) {
      throw new Error(`config/engine-capabilities/sga/${entry.file} is missing its routes map`);
    }
    if ((entry.featureSet === "macos-mlx" || entry.featureSet === "candle-cuda") && Object.keys(doc.routes).length === 0) {
      throw new Error(`config/engine-capabilities/sga/${entry.file} has zero routes`);
    }
    if (!doc.trainers || typeof doc.trainers !== "object" || Array.isArray(doc.trainers)) {
      throw new Error(`config/engine-capabilities/sga/${entry.file} is missing its trainers map`);
    }
    if (!doc.audio_routes || typeof doc.audio_routes !== "object" || Array.isArray(doc.audio_routes)) {
      throw new Error(`config/engine-capabilities/sga/${entry.file} is missing its audio_routes map`);
    }
  }
  if (root === repoRoot) {
    console.log(
      `OK: all ${SGA_CAPABILITY_EXPORTS.length} sga.capabilities/2 exports are present and pin-free (Cargo pin ${sha})`,
    );
  }
}

// The FLUX.2 compatibility audit is pin-keyed like the two checks above, and until sc-17760 this
// script did not know it existed.
//
/**
 * After a pin bump, every calibrated lane's compile-closure digest has to be re-derived (sc-17774).
 *
 * This replaces `verifyFlux2AuditWindow`, which gated the bump on ONE provider's hand-audited
 * compatibility window: it refused a bump that moved the pin past `flux2_dev`'s audited revision and
 * said nothing whatsoever about the other five calibrated lanes. Currency is now decided per lane by
 * a derived digest, so the thing a bump must not leave behind is a STALE closure config — and that
 * applies to every lane equally.
 *
 * Fail-closed and lane-agnostic, exactly like `config/inference-third-party-source.json`: the config
 * is keyed to a revision, and a mismatch is a hard stop with the regenerate command rather than a
 * silent pass. It runs BEFORE the rewrite, so re-running an unchanged bump refuses identically
 * instead of inheriting half-applied state.
 */
function verifyInferenceClosures(sha, root = repoRoot) {
  const path = join(root, INFERENCE_CLOSURES_RELATIVE);
  let config;
  try {
    config = JSON.parse(readFileSync(path, "utf8"));
  } catch (error) {
    throw new Error(
      `${INFERENCE_CLOSURES_RELATIVE} is missing or unreadable (${error?.message ?? error}). It ` +
        "carries the per-lane compile-closure digests calibration currency compares against.",
    );
  }
  if (config.inferenceRevision === sha) {
    if (root === repoRoot) console.log(`OK: per-lane closure digests are derived at ${sha}`);
    return;
  }
  throw new Error(
    `${INFERENCE_CLOSURES_RELATIVE} is derived at ${config.inferenceRevision ?? "(unset)"}, not ` +
      `${sha}. Calibration currency compares each provider's compile closure against this file, so ` +
      "a bump must re-derive it (seconds, no toolchain, no GPU):\n" +
      "  node scripts/inference-closure-digest.mjs --repo <inference clone> --write\n" +
      "  node scripts/backfill-closure-digests.mjs --repo <inference clone> --write\n" +
      "Then regenerate the matrix. Lanes whose closure did not move stay `current` across this " +
      "bump; only the ones that actually changed are demoted, and the regenerated files show which.",
  );
}

function verifyNoSkew() {
  // gen-core: reuse the repo's own CI-wired guard verbatim.
  console.log("$ bash scripts/check-gen-core-skew.sh sceneworks-worker --features backend-candle");
  execFileSync("bash", ["scripts/check-gen-core-skew.sh", "sceneworks-worker", "--features", "backend-candle"], {
    cwd: repoRoot,
    stdio: "inherit",
  });
  // mlx-rs: SceneWorks pins pmetal-mlx-rs directly; it has no dedicated guard, so confirm the bumped
  // inference did not pull a different fork revision.
  const mlx = distinctResolutions("pmetal-mlx-rs");
  if (mlx.size > 1) {
    throw new Error(
      `mlx-rs skew: ${mlx.size} pmetal-mlx-rs resolutions after the bump:\n  ${[...mlx].join("\n  ")}\n` +
        "Align the direct mlx-rs pin in crates/sceneworks-worker/Cargo.toml with the fork this " +
        "inference revision uses.",
    );
  }
  console.log(`OK: one pmetal-mlx-rs resolution (${[...mlx][0] ?? "not found"})`);
}

// --- self-test --------------------------------------------------------------------------------

function selfTest() {
  let rc = 0;
  const SHA = "a".repeat(40);
  const check = (name, ok) => {
    console.log(`  ${ok ? "ok" : "FAIL"}: ${name}`);
    if (!ok) rc = 1;
  };

  check(
    "tag pin becomes rev",
    repin(`gc = { git = "${INFERENCE_GIT}", tag = "runtime-2026.07.7" }`, SHA) ===
      `gc = { git = "${INFERENCE_GIT}", rev = "${SHA}" }`,
  );
  check(
    "rev pin bumps and keeps trailing options",
    repin(`rt = { git = "${INFERENCE_GIT}", rev = "bbbb", optional = true }`, SHA) ===
      `rt = { git = "${INFERENCE_GIT}", rev = "${SHA}", optional = true }`,
  );
  const mlx = `mlx-rs = { package = "pmetal-mlx-rs", git = "https://github.com/michaeltrefry/mlx-rs", rev = "38e1cc17" }`;
  check(
    "direct mlx-rs pin (other url) is left untouched",
    repin(`rt = { git = "${INFERENCE_GIT}", tag = "x" }\n${mlx}`, SHA).includes(mlx),
  );
  check(
    "every inference pin moves",
    (repin(
      `a = { git = "${INFERENCE_GIT}", tag = "x" }\nb = { git = "${INFERENCE_GIT}", rev = "y" }`,
      SHA,
    ).match(new RegExp(`rev = "${SHA}"`, "g")) || []).length === 2,
  );
  check(
    "root-manifest candle-kernels [patch] pin bumps",
    repin(`candle-kernels = { git = "${INFERENCE_GIT}", rev = "d68b8b45" }`, SHA) ===
      `candle-kernels = { git = "${INFERENCE_GIT}", rev = "${SHA}" }`,
  );
  const candlePatches = repin(
    `[patch."https://github.com/huggingface/candle"]\n` +
    `candle-core = { git = "${INFERENCE_GIT}", rev = "d68b8b45" }\n` +
    `candle-nn = { git = "${INFERENCE_GIT}", rev = "d68b8b45" }\n` +
    `candle-kernels = { git = "${INFERENCE_GIT}", rev = "d68b8b45" }\n` +
    `candle-metal-kernels = { git = "${INFERENCE_GIT}", rev = "d68b8b45" }\n`, SHA);
  check("root Candle patches repin together", (() => {
    try { verifyCandlePatches(candlePatches, SHA); return true; } catch { return false; }
  })());
  check("a missing vendored Metal kernels patch refuses a later pin", (() => {
    try {
      verifyCandlePatches(candlePatches.replace(/^candle-metal-kernels.*\n/m, ""), SHA);
      return false;
    } catch { return true; }
  })());
  check("a missing vendored core patch refuses a later pin", (() => {
    try { verifyCandlePatches(candlePatches.replace(/^candle-core.*\n/m, ""), SHA); return false; }
    catch { return true; }
  })());
  check("a missing native Linear hook patch refuses a later pin", (() => {
    try { verifyCandlePatches(candlePatches.replace(/^candle-nn.*\n/m, ""), SHA); return false; }
    catch { return true; }
  })());
  check("a core patch in another TOML section cannot satisfy the root patch", (() => {
    try {
      verifyCandlePatches(
        candlePatches.replace(/^candle-core.*\n/m, "") +
          `[workspace.dependencies]\ncandle-core = { git = "${INFERENCE_GIT}", rev = "${SHA}" }\n`,
        SHA);
      return false;
    } catch { return true; }
  })());
  let threw = false;
  try {
    repin(`foo = "bar"`, SHA);
  } catch {
    threw = true;
  }
  check("throws when no inference pin is present", threw);

  // Historical attestation revisions are reported without requiring a re-key (sc-23692).
  const attestations = {
    attestations: [
      { anchorId: "keyed-to-the-old-pin", attestedRevision: "b".repeat(40) },
      { anchorId: "keyed-to-this-pin", attestedRevision: SHA },
    ],
  };
  check(
    "a currency attestation keyed to another revision is reported, and one at the pin is not",
    JSON.stringify(staleCurrencyAttestations(attestations, SHA)) ===
      JSON.stringify([["keyed-to-the-old-pin", "b".repeat(40)]]),
  );
  check(
    "an attestation file with no entries reports nothing",
    staleCurrencyAttestations({ attestations: [] }, SHA).length === 0 &&
      staleCurrencyAttestations({}, SHA).length === 0,
  );

  // Runtime and adapter provenance now derive from the neutral core dependency declaration;
  // only dependency manifests move. Historical producer receipts are not stamp targets.
  const OLD_SHA = "b".repeat(40);
  const OLD_COMMIT = "c".repeat(40);
  const CURRENT_COMMIT = "d".repeat(40);
  const duplicateLock = `
[[package]]
name = "mlx-gen"
version = "0.0.0"
source = "git+${INFERENCE_GIT}?rev=${OLD_SHA}#${OLD_COMMIT}"

[[package]]
name = "mlx-gen"
version = "0.0.0"
source = "git+${INFERENCE_GIT}?rev=${SHA}#${CURRENT_COMMIT}"
`;
  check(
    "duplicate lock revisions select only the stale source-qualified package",
    packageSpecsForUpdate("mlx-gen", SHA, duplicateLock).join("\n") ===
      `git+${INFERENCE_GIT}?rev=${OLD_SHA}#mlx-gen@0.0.0`,
  );
  check(
    "new inference packages absent from the old lock are not passed to cargo update -p",
    packageSpecsForUpdate("sceneworks-gen-core-new-policy", SHA, duplicateLock).length === 0,
  );
  check(
    "stale inference lock revisions are detected",
    lockHasStaleInferenceRevision(SHA, duplicateLock),
  );
  check(
    "a lock containing only the requested revision is clean",
    !lockHasStaleInferenceRevision(
      SHA,
      duplicateLock.replaceAll(OLD_SHA, SHA).replaceAll(OLD_COMMIT, CURRENT_COMMIT),
    ),
  );
  let lockFixture = duplicateLock;
  let lockUpdates = 0;
  let lockVerifications = 0;
  const reconcileFixture = (manifestsAlreadyPinned) =>
    reconcileCargoLock(SHA, manifestsAlreadyPinned, {
      readLock: () => lockFixture,
      // Model Cargo's problematic behavior directly: another update of an already-current lock
      // would change unrelated bytes. The second reconciliation must therefore verify, not call
      // this mutator again.
      update: () => {
        lockUpdates += 1;
        lockFixture =
          duplicateLock.replaceAll(OLD_SHA, SHA).replaceAll(OLD_COMMIT, CURRENT_COMMIT) +
          `# unrelated-edge-form-${lockUpdates}\n`;
      },
      verify: () => {
        lockVerifications += 1;
      },
    });
  reconcileFixture(false);
  const lockAfterTransition = lockFixture;
  reconcileFixture(true);
  check(
    "a second exact-pin reconciliation verifies without rewriting lock bytes",
    lockUpdates === 1 && lockVerifications === 1 && lockFixture === lockAfterTransition,
  );
  let staleLockRepairs = 0;
  reconcileCargoLock(SHA, true, {
    readLock: () => duplicateLock,
    update: () => {
      staleLockRepairs += 1;
    },
    verify: () => {},
  });
  check(
    "a stale lock is repaired even when manifests already carry the target pin",
    staleLockRepairs === 1,
  );
  const provenanceOnlyRepair = [
    { current: "cargo-at-target", bumped: "cargo-at-target", updatesCargoLock: true },
    { current: "old-provenance", bumped: "new-provenance", updatesCargoLock: false },
  ];
  let provenanceOnlyUpdates = 0;
  let provenanceOnlyVerifications = 0;
  reconcileCargoLock(SHA, cargoManifestsAlreadyPinned(provenanceOnlyRepair), {
    readLock: () =>
      duplicateLock.replaceAll(OLD_SHA, SHA).replaceAll(OLD_COMMIT, CURRENT_COMMIT),
    update: () => {
      provenanceOnlyUpdates += 1;
    },
    verify: () => {
      provenanceOnlyVerifications += 1;
    },
  });
  check(
    "a provenance-only repair verifies the current lock without updating it",
    provenanceOnlyUpdates === 0 && provenanceOnlyVerifications === 1,
  );
  check(
    "a Cargo manifest transition still requires an update",
    !cargoManifestsAlreadyPinned([
      { current: "old-pin", bumped: "new-pin", updatesCargoLock: true },
    ]),
  );
  let metadataInvocation = null;
  verifyCargoLockCurrent("/self-test/repo", (command, args, options) => {
    metadataInvocation = { command, args, options };
  });
  check(
    "current-lock verification resolves the full locked graph without mutating it",
    metadataInvocation?.command === "cargo" &&
      metadataInvocation?.args.join(" ") === "metadata --locked --format-version 1" &&
      metadataInvocation?.options.cwd === "/self-test/repo" &&
      !metadataInvocation?.args.includes("--no-deps"),
  );
  // --- sga.capabilities/2 exports, over a real fixture tree (SW-6983 / REG-3 / M8) -----------
  const sgaDoc = (entry, extra = {}) => ({
    schema_version: "sga.capabilities/2",
    feature_set: entry.featureSet,
    backend: entry.backend,
    platform: entry.platform,
    routes: entry.featureSet === "ios-llm-only" ? {} : { x: { id: "x" } },
    trainers: {},
    audio_routes: {},
    ...extra,
  });
  const fixture = ({
    omit = null,
    legacyFile = null,
    mutate = null,
  } = {}) => {
    const root = mkdtempSync(join(tmpdir(), "bump-inference-sga-facts-"));
    const sgaDir = join(root, "config/engine-capabilities/sga");
    mkdirSync(sgaDir, { recursive: true });
    for (const entry of SGA_CAPABILITY_EXPORTS) {
      if (entry.file === omit) continue;
      const doc = sgaDoc(entry);
      mutate?.(doc, entry);
      writeFileSync(join(sgaDir, entry.file), `${JSON.stringify(doc, null, 2)}\n`);
    }
    if (legacyFile) {
      const target = join(root, "config/engine-capabilities", legacyFile);
      mkdirSync(dirname(target), { recursive: true });
      writeFileSync(target, "{}\n");
    }
    return root;
  };
  const verifyFacts = (options) => {
    const root = fixture(options);
    try {
      verifyEngineCapabilityFacts(SHA, root);
      return null;
    } catch (error) {
      return error?.message ?? String(error);
    } finally {
      rmSync(root, { recursive: true, force: true });
    }
  };

  check("a complete sga.capabilities/2 tree verifies", verifyFacts() === null);
  const missingProfile = verifyFacts({ omit: "ios-media.json" });
  check(
    "a missing sga.capabilities/2 profile fails coverage",
    !!missingProfile && /ios-media\.json/.test(missingProfile),
  );
  const pinnedStamp = verifyFacts({
    mutate: (doc, entry) => {
      if (entry.file === "macos-mlx.json") doc.generatedFrom = { inferenceRevision: SHA };
    },
  });
  check(
    "pin-stamped sga.capabilities/2 export is refused (M8)",
    !!pinnedStamp && /pin-free/.test(pinnedStamp),
  );
  const retiredLegacy = verifyFacts({ legacyFile: "capabilities.mlx.json" });
  check(
    "retired legacy capabilities.mlx.json is refused (REG-3)",
    !!retiredLegacy && /retired legacy capability dump/.test(retiredLegacy),
  );
  const emptyDesktopRoutes = verifyFacts({
    mutate: (doc, entry) => {
      if (entry.file === "candle-cuda.json") doc.routes = {};
    },
  });
  check(
    "empty desktop routes map is refused",
    !!emptyDesktopRoutes && /has zero routes/.test(emptyDesktopRoutes),
  );
  // M8 semantic equality: syncSgaCapabilityExports leaves equal exports untouched and writes only diffs.
  {
    const root = fixture();
    try {
      const unchanged = syncSgaCapabilityExports("/unused", root, {
        exportProfile: (entry, outPath) => {
          writeFileSync(outPath, `${JSON.stringify(sgaDoc(entry))}\n`);
        },
        log: () => {},
      });
      check("M8: semantically equal sga exports cause zero artifact churn", unchanged.length === 0);
      const changed = syncSgaCapabilityExports("/unused", root, {
        exportProfile: (entry, outPath) => {
          const extra = entry.file === "macos-mlx.json" ? { routes: { x: { id: "x" }, y: { id: "y" } } } : {};
          writeFileSync(outPath, `${JSON.stringify(sgaDoc(entry, extra))}\n`);
        },
        log: () => {},
      });
      check(
        "M8: semantic change updates only the affected sga export",
        changed.length === 1 && changed[0] === "macos-mlx.json",
      );
    } finally {
      rmSync(root, { recursive: true, force: true });
    }
  }

  // SW-6056: the bump itself must refresh the exports. `main` is not drivable over a fixture (it
  // rewrites the real tree), so its source is checked for the call inside the checkout callback.
  {
    const body = main.toString();
    const checkout = body.indexOf("withInferenceCheckout(");
    const stage = body.indexOf(
      "withRevisionWorktree(repo, sha, (checkout) => stageSgaCapabilityExports(checkout))",
    );
    // Searched from the checkout callback on: the same names also appear in earlier comments.
    const lockWrite = body.indexOf("reconcileCargoLock(", checkout);
    const firstWrite = Math.min(
      ...["deriveInferenceClosures(", "writeFileSync(m.path"].map((call) =>
        body.indexOf(call, checkout),
      ),
      lockWrite,
    );
    const apply = body.indexOf("applySgaCapabilityExports(stagedSga)");
    check(
      "a pin bump regenerates the sga.capabilities/2 exports from the pinned checkout",
      checkout >= 0 && stage > checkout && apply > stage && apply < body.indexOf("verifyLicenseAudit();"),
    );
    check(
      "the sga exports are staged before the bump writes anything and applied after the lockfile",
      stage >= 0 && firstWrite > 0 && stage < firstWrite && apply > lockWrite,
    );
  }
  // A failing export leaves the tree untouched and its scratch directory removed.
  {
    const root = fixture();
    let scratch = null;
    try {
      const before = readFileSync(join(root, "config/engine-capabilities/sga/macos-mlx.json"), "utf8");
      let threw = false;
      try {
        stageSgaCapabilityExports("/unused", {
          exportProfile: (entry, outPath) => {
            scratch = dirname(outPath);
            if (entry.file === "macos-mlx.json") throw new Error("no export binary");
            writeFileSync(outPath, `${JSON.stringify(sgaDoc(entry))}\n`);
          },
        });
      } catch {
        threw = true;
      }
      const after = readFileSync(join(root, "config/engine-capabilities/sga/macos-mlx.json"), "utf8");
      let scratchGone = true;
      try {
        readdirSync(scratch);
        scratchGone = false;
      } catch {
        scratchGone = true;
      }
      check(
        "a failed sga export stops before any write and removes its scratch",
        threw && before === after && scratchGone,
      );
    } finally {
      rmSync(root, { recursive: true, force: true });
    }
  }

  // --- the FLUX.2 audited window (sc-17760) --------------------------------------------------
  //
  // Driven over a fixture tree for the same reason as the facts checks: this guard exists because a
  // sc-17774: the guard is now lane-agnostic, so the self-test is too. The regression it protects
  // is unchanged in shape — #2120 moved the pin with the derived config left behind and every check
  // in this script stayed green — but it now covers all six calibrated lanes rather than `flux2_dev`
  // alone. Both directions are exercised: a matching config must PASS, or the failing side proves
  // only that the function throws.
  const closureFixture = (recordedRevision) => {
    const root = mkdtempSync(join(tmpdir(), "bump-inference-closures-"));
    mkdirSync(join(root, "config"), { recursive: true });
    if (recordedRevision !== null) {
      writeFileSync(
        join(root, INFERENCE_CLOSURES_RELATIVE),
        JSON.stringify({
          inferenceRevision: recordedRevision,
          providers: { "mlx:qwen_image": { crate: "crates/media/mlx-gen/mlx-gen-qwen-image" } },
        }),
      );
    }
    try {
      verifyInferenceClosures(SHA, root);
      return null;
    } catch (error) {
      return error?.message ?? String(error);
    } finally {
      rmSync(root, { recursive: true, force: true });
    }
  };
  check("a closure config derived at the new pin passes", closureFixture(SHA) === null);
  const staleClosures = closureFixture("b".repeat(40));
  check("a closure config left at the previous pin is refused", !!staleClosures);
  check(
    "the refusal names both revisions and the two commands that re-derive them",
    !!staleClosures &&
      staleClosures.includes(SHA) &&
      staleClosures.includes("b".repeat(40)) &&
      /inference-closure-digest\.mjs/.test(staleClosures) &&
      /backfill-closure-digests\.mjs/.test(staleClosures),
  );
  check(
    "the refusal says unmoved lanes stay current, so a bump is not read as a blanket demotion",
    !!staleClosures && /stay `current` across this/.test(staleClosures),
  );
  const missingClosures = closureFixture(null);
  check(
    "a missing closure config is refused rather than skipped",
    !!missingClosures && /missing or unreadable/.test(missingClosures),
  );
  // The one assertion against the REAL file — the same argument this script's header makes for
  // wiring the self-test into `npm run check` at all.
  const shippedClosures = JSON.parse(readFileSync(INFERENCE_CLOSURES, "utf8"));
  check(
    "the shipped closure config is derived at the pin this repo actually carries",
    SHA_RE.test(shippedClosures.inferenceRevision) &&
      Object.keys(shippedClosures.providers ?? {}).length > 0,
  );

  // `pinnedRevision` supplies the previous pin for the bump's own reporting, so its ambiguous cases
  // still need pinning down.
  const PREVIOUS_PIN = "b".repeat(40);
  const OTHER_PIN = "e".repeat(40);
  check(
    "the previous pin is read off the inference lines",
    pinnedRevision(
      `a = { git = "${INFERENCE_GIT}", rev = "${PREVIOUS_PIN}" }\nb = { git = "${INFERENCE_GIT}", rev = "${PREVIOUS_PIN}", optional = true }`,
    ) === PREVIOUS_PIN,
  );
  check(
    "a tag-pinned manifest reports an unknown previous pin",
    pinnedRevision(`a = { git = "${INFERENCE_GIT}", tag = "runtime-2026.07.7" }`) === null,
  );
  check(
    "disagreeing inference lines report an unknown previous pin rather than the first one",
    pinnedRevision(
      `a = { git = "${INFERENCE_GIT}", rev = "${PREVIOUS_PIN}" }\nb = { git = "${INFERENCE_GIT}", rev = "${OTHER_PIN}" }`,
    ) === null,
  );
  check(
    "the direct mlx-rs pin (other url) is not mistaken for the inference pin",
    pinnedRevision(
      `mlx = { git = "https://github.com/michaeltrefry/mlx-rs", rev = "${OTHER_PIN}" }\na = { git = "${INFERENCE_GIT}", rev = "${PREVIOUS_PIN}" }`,
    ) === PREVIOUS_PIN,
  );

  // The license-audit restamp (sc-18420). The bug this pins is subtle and cost the epic's pin advance
  // a manual repair: the deriver read the recomputed digest out of `execFileSync`'s thrown error, and
  // sc-19751 made check-license-coverage.mjs report-only, so the checker exits 0, nothing throws, and
  // the restamp silently never fired — while `verifyLicenseAudit` graded the same exit code and also
  // passed. Both fields the checker grades by COUNT were never written at all.
  //
  // The fake deriver mirrors the real one where it matters: its digest is a function of the record on
  // disk, so a restamp taken before the population facts land is visibly the wrong digest.
  const AUDIT_FIXTURE = {
    _comment: `Pin ${PREVIOUS_PIN.slice(0, 8)} records 600 provenance candidates and 90 production-Rust crate prefixes.`,
    inferenceRevision: PREVIOUS_PIN,
    auditDigest: "0".repeat(64),
    includeSites: [{ source: "a", included: "b", disposition: "artifact" }],
    provenanceScan: {
      scanner: "scripts/scan-inference-provenance.mjs",
      revision: PREVIOUS_PIN,
      matchedFiles: 600,
      populationSha256: "1".repeat(64),
    },
    crateCoverage: {
      scanner: "scripts/scan-inference-provenance.mjs",
      revision: PREVIOUS_PIN,
      cratePrefixes: 90,
      cratePopulationSha256: "2".repeat(64),
    },
  };
  let stored = structuredClone(AUDIT_FIXTURE);
  const auditWrites = [];
  const fakeDerive = (audit = stored) => {
    const summary = audit._comment ?? "";
    const summaryErrors = [];
    if (!summary.includes(audit.inferenceRevision.slice(0, 8))) {
      summaryErrors.push(
        `inference source audit _comment does not name current pin ${audit.inferenceRevision.slice(0, 8)}.`,
      );
    }
    if (!summary.includes(`${audit.provenanceScan.matchedFiles} provenance candidates`)) {
      summaryErrors.push(
        `inference source audit _comment does not name current population ${audit.provenanceScan.matchedFiles} provenance candidates.`,
      );
    }
    if (!summary.includes(`${audit.crateCoverage.cratePrefixes} production-Rust crate prefixes`)) {
      summaryErrors.push(
        `inference source audit _comment does not name current population ${audit.crateCoverage.cratePrefixes} production-Rust crate prefixes.`,
      );
    }
    return {
      provenanceMatchedFiles: 626,
      provenancePopulationSha256: "3".repeat(64),
      cratePrefixes: 94,
      cratePopulationSha256: "4".repeat(64),
      auditDigest: `digest-of:${audit.provenanceScan.matchedFiles}:${audit.crateCoverage.cratePrefixes}`,
      auditSummaryErrors: summaryErrors,
    };
  };
  deriveLicenseAudit(SHA, "/self-test/inference", {
    scan: () => "",
    derive: fakeDerive,
    readAudit: () => structuredClone(stored),
    writeAudit: (record) => {
      stored = structuredClone(record);
      auditWrites.push(structuredClone(record));
    },
    log: () => {},
  });
  check(
    "the audit digest is restamped even though the checker exits 0 and throws nothing",
    stored.auditDigest === "digest-of:626:94",
  );
  check(
    "the population COUNTS the checker grades are written, not only the population hashes",
    stored.provenanceScan.matchedFiles === 626 && stored.crateCoverage.cratePrefixes === 94,
  );
  check(
    "the digest is sealed after the population facts, never over the pre-scan record",
    auditWrites.length === 2 && stored.auditDigest !== "digest-of:600:90",
  );
  check(
    "every revision-keyed field moves to the new pin",
    stored.inferenceRevision === SHA &&
      stored.provenanceScan.revision === SHA &&
      stored.crateCoverage.revision === SHA,
  );
  check(
    "unrelated audit content is carried through untouched",
    JSON.stringify(stored.includeSites) === JSON.stringify(AUDIT_FIXTURE.includeSites),
  );

  const verifyDrift = (mutate, messages = []) => {
    const audit = mutate(structuredClone(stored));
    try {
      verifyLicenseAudit({
        report: () => {},
        derive: () => fakeDerive(audit),
        readAudit: () => audit,
        log: (message) => messages.push(message),
      });
      return null;
    } catch (error) {
      return error.message;
    }
  };
  const summaryMessages = [];
  const staleSummary = verifyDrift((audit) => audit, summaryMessages);
  const advisory = summaryMessages.join("\n");
  check(
    "historical human prose is advisory, names the new inventory, and is never rewritten as a new review",
    staleSummary === null && /advisory/.test(advisory) &&
      /no new human review is claimed/.test(advisory) &&
      new RegExp(SHA.slice(0, 8)).test(advisory) &&
      /626 provenance candidates/.test(advisory) &&
      /94 production-Rust crate prefixes/.test(advisory) &&
      stored._comment === AUDIT_FIXTURE._comment,
  );
  stored._comment =
    `Pin ${SHA.slice(0, 8)} records 626 provenance candidates and 94 production-Rust crate prefixes; ` +
    `the prior pin was ${PREVIOUS_PIN.slice(0, 8)}.`;
  check("a fully restamped audit passes verification", verifyDrift((audit) => audit) === null);
  const skippedCount = verifyDrift((audit) => {
    audit.provenanceScan.matchedFiles = 600;
    return audit;
  });
  check(
    "a graded field the deriver failed to write refuses, and the refusal NAMES it",
    !!skippedCount &&
      /provenanceScan\.matchedFiles: wrote 600, checker computes 626/.test(skippedCount),
  );
  const skippedCrates = verifyDrift((audit) => {
    audit.crateCoverage.cratePrefixes = 90;
    return audit;
  });
  check(
    "the crate-prefix population count is graded on the same footing",
    !!skippedCrates && /crateCoverage\.cratePrefixes: wrote 90, checker computes 94/.test(skippedCrates),
  );
  const missingPopulation = verifyDrift((audit) => {
    delete audit.provenanceScan.populationSha256;
    return audit;
  });
  check(
    "a missing inventory integrity hash remains fatal, independent of historical human prose",
    !!missingPopulation && /provenanceScan\.populationSha256: wrote undefined/.test(missingPopulation),
  );
  const malformedPopulation = verifyDrift((audit) => {
    audit.provenanceScan.matchedFiles = "626";
    return audit;
  });
  check(
    "a malformed inventory population type remains fatal",
    !!malformedPopulation && /provenanceScan\.matchedFiles/.test(malformedPopulation),
  );
  const staleDigest = verifyDrift((audit) => {
    audit.auditDigest = "0".repeat(64);
    return audit;
  });
  check(
    "a stale digest is caught here rather than by an exit code the report no longer sets",
    !!staleDigest && /auditDigest: wrote 0{64}/.test(staleDigest),
  );

  console.log(rc === 0 ? "self-test: PASS" : "self-test: FAIL");
  process.exit(rc);
}

// --- entrypoint -------------------------------------------------------------------------------

// Every argument the CLI understands. A bump shallow-fetches a clone, rewrites three manifests and
// runs `cargo update`, so an argument this script cannot parse has to stop it BEFORE any of that.
// Until 2026-10-15 nothing was validated: `--help` fell through to a REAL bump against the latest
// inference SHA (that is how one agent started a bump it never asked for), and so did a typo
// (`--halp`) or a SHA passed positionally instead of after `--sha` — the worst case, because the
// caller naming a revision got the newest one instead.
const VALUE_FLAGS = new Set(["--sha", "--repo", "--capability-artifacts"]);
const KNOWN_FLAGS = new Set(["--help", "-h", "--dry-run", "--self-test", "--no-deps", ...VALUE_FLAGS]);

const USAGE = [
  "usage: node scripts/bump-inference.mjs [options]",
  "",
  "  --sha <sha40>   pin a specific inference revision (default: latest inference main)",
  "  --repo <path>   derive from an existing inference checkout instead of a shallow fetch",
  "  --capability-artifacts <path>  use exact-source inference CI exports in candle/ and mlx/",
  "  --dry-run       print the target SHA and any refusal; write nothing",
  "  --no-deps       skip the cargo dependency refresh",
  "  --self-test     exercise the pin rewrite and the facts checks",
  "  -h, --help      print this and exit without bumping",
].join("\n");

/** Argument check that runs before the bump touches the network or a single file. */
export function parseCliArgs(args) {
  for (let i = 0; i < args.length; i += 1) {
    const arg = args[i];
    if (VALUE_FLAGS.has(arg)) {
      i += 1; // its value, whatever it looks like
      continue;
    }
    if (!KNOWN_FLAGS.has(arg)) return { error: `unexpected argument: ${arg}` };
  }
  return { help: args.includes("--help") || args.includes("-h") };
}

function main() {
  const args = process.argv.slice(2);
  const cli = parseCliArgs(args);
  if (cli.error) {
    console.error(`bump-inference: ${cli.error}\n\n${USAGE}`);
    process.exit(2);
  }
  if (cli.help) {
    console.log(USAGE);
    return;
  }
  if (args.includes("--self-test")) return selfTest();

  const dryRun = args.includes("--dry-run");
  const shaIdx = args.indexOf("--sha");
  const sha = shaIdx >= 0 ? (args[shaIdx + 1] || "") : latestInferenceSha();
  if (!SHA_RE.test(sha)) {
    console.error(`bump-inference: not a 40-char commit SHA: ${sha}`);
    process.exit(2);
  }
  // An inference checkout to derive from. Optional — one is shallow-fetched otherwise (sc-19758).
  const repoIdx = args.indexOf("--repo");
  const explicitRepo = repoIdx >= 0 ? resolve(args[repoIdx + 1] ?? "") : null;
  const artifactsIdx = args.indexOf("--capability-artifacts");
  const capabilityArtifacts = artifactsIdx >= 0 ? resolve(args[artifactsIdx + 1] ?? "") : null;

  // Three files the tool can safely rewrite: the worker's direct deps, the root's Candle
  // [patch], and the worker's semantic-provenance stamp. They must land on the same rev, so bump
  // them as one unit. `cargo update` below refreshes a fourth, Cargo.lock.
  //
  // Two further files also carry the revision and are DELIBERATELY left manual, not overlooked:
  // config/inference-third-party-source.json and scripts/scan-inference-provenance.mjs. Those are
  // audit sites -- their revision is a label on a scan result (candidate inventory, population
  // hash, audit digest). Substituting the string without re-running the scan would fake an audit,
  // so a bump must re-run scan-inference-provenance.mjs and recompute the digest by hand:
  //
  //   node scripts/scan-inference-provenance.mjs --repo <inference> \
  //     --write config/inference-provenance-candidates.tsv \
  //     --write-crates config/inference-crate-prefixes.txt
  //
  // Both inventories matter. The candidate TSV is heuristic (a marker regex over doc comments); the
  // crate-prefix list is not, and every production-Rust crate it lists must be classified — ported
  // area or explicit `crateDispositions` decision — or check-license-coverage.mjs FAILS. That guard
  // exists because a whole new crate once slipped the marker vocabulary and shipped unclassified
  // (sc-15138 -> sc-15191).
  const manifests = [
    // DISCOVERED, not enumerated. A hand-written list is exactly how
    // `crates/sceneworks-memory-adapter` got stranded on the previous revision: the crate was
    // added later and nobody remembered to add its manifest here, so the bump rewrote two of the
    // three and left one behind. Discovery makes the next such crate correct by default.
    ...inferenceManifests().map((path) => ({
      path,
      rewrite: (text) => repin(path === ROOT_MANIFEST ? prepareInferencePatches(text, sha) : text, sha, path),
      updatesCargoLock: true,
    })),
  ].map(({ path, rewrite, updatesCargoLock = false }) => {
    const current = readFileSync(path, "utf8");
    return { path, current, bumped: rewrite(current), updatesCargoLock };
  });
  // NOTE: "manifests already say `sha`" is NOT the same as "the lockfile agrees". This used to
  // early-return on the manifests alone, so a tree whose manifests were correct but whose
  // `Cargo.lock` still carried the previous revision could never self-heal -- re-running the script
  // just said "already pinned" and did nothing. That is precisely the state a partially-applied bump
  // leaves behind. `reconcileCargoLock()` still repairs that case, but does not misuse
  // `cargo update -p` as a verifier once the lock is current: Cargo can alternate unrelated duplicate
  // dependency edges on otherwise identical update runs. The clean path uses `cargo metadata
  // --locked` instead, then `verifyNoSkew()` catches divergences (gen-core, pmetal-mlx-rs) that no
  // revision-string comparison can see.
  // Captured before anything is written: after the rewrite loop below the previous revision is gone
  // from the tree, and `verifyFlux2AuditWindow` needs it to tell a bump that MOVES the pin out of
  // the audited FLUX.2 window from one that merely inherits a pin already outside it.
  const previousPin = pinnedRevision(manifests.find((m) => m.path === MANIFEST)?.current ?? "");
  if (!dryRun) {
    verifyCandlePatches(manifests.find((m) => m.path === ROOT_MANIFEST)?.bumped ?? "", sha);
  }
  if (cargoManifestsAlreadyPinned(manifests)) {
    console.log(
      lockHasStaleInferenceRevision(sha)
        ? `bump-inference: manifests already pinned at ${sha}, but the lockfile is STALE; repairing`
        : `bump-inference: manifests already pinned at ${sha}; verifying the lockfile agrees`,
    );
  }
  console.log(
    `bump-inference: pinning inference (${[...inferenceUpdateCrates(), ...PATCHED_CRATES].join(", ")}) -> ${sha}`,
  );
  // BEFORE anything is written, unlike every other verifier in this script — and that placement is
  // the difference between a guard and a formality. The sibling guards run post-write and still
  // fail on a re-run, because re-running does not refresh a licence scan or a facts dump. This one
  // keys on a TRANSITION, so a post-write refusal would launder itself: the refused run has already
  // moved the manifests, the next invocation sees `previousPin === sha`, and the warn branch lets
  // the demotion through. Refusing here leaves the tree untouched, so the second run refuses
  // identically. It also costs nothing to move — the check reads two strings and a JSON file.
  //
  // Under `--dry-run` the same call reports instead of throwing: with nothing written there is no
  // incomplete state to protect, and this is the cheapest place to learn that a bump you are
  // considering owes a ~15 min audit re-run on the CUDA box.
  if (dryRun) {
    try {
      verifyInferenceClosures(sha);
    } catch (error) {
      console.warn(`bump-inference: this bump WOULD be refused —\n${error?.message ?? error}`);
    }
    console.log("bump-inference: dry run, no files written");
    return;
  }
  // sc-19758: derive, then verify. Everything below is a mechanical function of the new pin, so the
  // bump produces it instead of aborting with instructions for producing it. The verifiers are kept
  // and still run — they now grade the derivation rather than the caller's diligence.
  reportCrossLaneWork(sha);
  reportStaleCurrencyAttestations(sha);
  // Every step that reads the checkout runs inside the callback: a fetched clone is removed after
  // the audit rescan, or as soon as any step before it throws.
  withInferenceCheckout(sha, explicitRepo, (repo) => {
    // The embedded `sga.capabilities/2` exports are a function of the pinned engine (a new
    // conditioning kind, provider or route only reaches SceneWorks' registry through them), so the
    // bump regenerates them from the same checkout. Until SW-6056 this was defined but never called
    // and every capability-changing bump refreshed the exports by hand; `verifyEngineCapabilityFacts`
    // below only checks their shape, not that they match the new pin. They are EXPORTED here, before
    // anything in the tree is written, so a missing export binary leaves the bump unapplied; they
    // are written after the lockfile, touching only semantic diffs (M8). Exact-source CI artifacts
    // provide the same staged inputs on a host that cannot build the Apple binaries.
    const stagedSga = capabilityArtifacts
      ? stageVerifiedSgaCapabilityArtifacts(repo, sha, capabilityArtifacts)
      : withRevisionWorktree(repo, sha, (checkout) => stageSgaCapabilityExports(checkout));
    try {
      const producerManifest = execFileSync("git", ["-C", repo, "show", `${sha}:Cargo.toml`], { encoding: "utf8" });
      const root = manifests.find((entry) => entry.path === ROOT_MANIFEST);
      root.bumped = prepareCandleNnPatch(root.bumped, producerManifest, sha);
      deriveInferenceClosures(sha, repo, !explicitRepo);
      verifyInferenceClosures(sha);
      for (const m of manifests) {
        if (m.bumped === m.current) {
          console.log(`  unchanged ${m.path} (already at ${sha})`);
          continue;
        }
        writeFileSync(m.path, m.bumped);
        console.log(`  wrote ${m.path}`);
      }
      reconcileCargoLock(sha, cargoManifestsAlreadyPinned(manifests), { rootManifest: root.bumped });
      verifyCandleNnResolution(root.bumped, readFileSync(LOCKFILE, "utf8"), sha);
      verifyNoSkew();
      applySgaCapabilityExports(stagedSga);
      // Historical measurement and inspection artifacts are deliberately not regenerated on a pin
      // bump. Their recorded revisions remain provenance; measurement campaigns run once at epic end.
      deriveLicenseAudit(sha, repo);
    } finally {
      discardStagedSgaExports(stagedSga);
    }
  });
  verifyLicenseAudit();
  // Beside the licence re-scan for the same reason: both are pin-keyed artifacts that need an input
  // this script cannot synthesize (a local inference clone / a lane that links engines), so both
  // fail closed here rather than in parity CI ten minutes later. sc-16965.
  verifyEngineCapabilityFacts(sha);
  console.log("bump-inference: done");
}

// Guarded so scripts/bump-inference.test.mjs can import `withInferenceCheckout` without starting a
// bump. Same check as scripts/inference-closure-digest.mjs, which explains why it is `fileURLToPath`.
if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  try {
    main();
  } catch (err) {
    console.error(`bump-inference: ${err?.message ?? err}`);
    process.exit(1);
  }
}
