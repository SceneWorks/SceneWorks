#!/usr/bin/env node

/**
 * sc-18098 — the stale-lane batch report (epic 18093 R3).
 *
 * WHAT THIS IS FOR
 *
 * Measurement currency used to be treated as a correctness gate: a lane whose provider compile
 * closure had moved was DEMOTED, and the only remedy was a re-capture. Epic 18093 retired that.
 * `crates/sceneworks-worker/src/ladder_margin_policy.rs` (sc-18095/18096/18097) keeps stale-closure
 * measured evidence ELIGIBLE, serving its measured numbers behind a widened admission margin, and
 * admits estimate-backed candidates behind a wider one still. Currency is therefore a SIGNAL about
 * how much conservatism the runtime is currently buying, not a per-PR obligation.
 *
 * A signal needs somewhere to be read. That is this script: an on-demand batch view of which lanes
 * are stale, how much of the corpus and of the shipped admission surface each one covers, and the
 * margin widening the runtime is applying to it right now. Nothing here runs in `npm run check`,
 * `npm run rust:check`, the pre-push hook or CI — wiring it into a gate would rebuild exactly the
 * per-PR pressure R3 exists to remove.
 *
 * WHAT "STALE" MEANS HERE — the same predicate the runtime uses, not a lookalike
 *
 * A lane is `<backend>:<provider>`, keyed exactly as `config/inference-provider-closures.json`
 * and `memory-calibration-harness.mjs#evidenceSemantics` key it. A record or manifest calibration
 * binding is stale when the closure digest it was captured under differs from the live digest for
 * its own lane. The live table is loaded through `validatedInferenceClosures`.
 *
 * TWO POPULATIONS, KEPT SEPARATE
 *
 *   RECORDS  — `docs/generated/memory-calibration-evidence.json`. The measurement corpus. What a
 *              re-capture would have to reproduce.
 *   BINDINGS — every `inferenceClosureDigest` in `config/manifests/builtin.models.jsonc`. The
 *              SHIPPED admission surface: these are what the worker's fit gates actually consult, so
 *              a stale binding is a production decision running under a widened margin today, while
 *              a stale record is only corpus debt. They are ranked in that order for that reason.
 *
 * THE BINDING POPULATION IS THE LOCATOR'S, NOT THIS FILE'S
 *
 * The first version of this report walked `<model>.<backend>.calibrations[]` and called it the
 * admission surface. That is 31 of the manifest's 33 bindings. The missing two are `turboFit` and
 * `candle.control` — whole-block fits that sit OUTSIDE `calibrations[]`, are read by
 * `vram_gate.rs` and `krea_control_fit.rs`, and are exactly the pair sc-17989 dragged back under the
 * closure gate after they had sat outside it for the whole of sc-17774. Re-deriving the population
 * reopened that hole in a new file: `candle:krea_2_turbo` and `candle:krea_2_turbo_control` printed
 * as "declared but never captured" while both were stale production bindings.
 *
 * So the population comes from `backfill-closure-digests.mjs#stampManifest` — the CI gate's own
 * locator, brace-depth accurate and orphan-checked — and this file refuses to run if that locator
 * reports a skipped or orphaned digest. Model attribution (the MODELS column) is read off the
 * parsed manifest and cross-checked against the locator's per-lane counts, so the cosmetic walk
 * cannot quietly disagree with the authoritative one.
 *
 * MARGIN: DERIVED, NEVER RESTATED
 *
 * The widening column is `recaptureSpread` from `scripts/derive-ladder-margins.mjs`, computed
 * over the same evidence corpus this report reads. That module's constants are pinned against
 * `crates/sceneworks-worker/src/ladder_margin_policy.rs` by `scripts/derive-ladder-margins.test.mjs`,
 * so the number printed here is the number the runtime applies, and a drift on either side reds that
 * test. No margin literal appears in this file.
 *
 * Run: `node scripts/stale-lane-report.mjs [--json]`  (`npm run report:stale-lanes`)
 */

import { readFile } from "node:fs/promises";
import path from "node:path";
import process from "node:process";
import { fileURLToPath } from "node:url";

import { recordsNeedingDigest, stampManifest } from "./backfill-closure-digests.mjs";
import { projectBuiltinMemoryEvidence } from "./lib/builtin-memory-evidence.mjs";
import { deriveMargins } from "./derive-ladder-margins.mjs";
import { inferencePinFromCargo } from "./inference-closure-digest.mjs";
import { stripJsoncComments } from "./lib/jsonc.mjs";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");

export const SOURCE_PATHS = Object.freeze({
  closures: "config/inference-provider-closures.json",
  evidence: "docs/generated/memory-calibration-evidence.json",
  manifest: "config/manifests/builtin.models.jsonc",
  registryEvidence: "config/manifests/registry/evidence.json",
  cargo: "Cargo.toml",
  plan: "config/memory-calibration-plan.json",
  mlxCapabilities: "config/engine-capabilities/sga/macos-mlx.json",
  candleCapabilities: "config/engine-capabilities/sga/candle-cuda.json",
  controlWeights: "crates/sceneworks-core/src/control_weights.rs",
  yue2ProfilePlan: "config/yue2-memory-profile-plan.json",
});

/**
 * Provenance for the PROFILE-HARNESS partition (sc-23001), printed like {@link MARGIN_SOURCE}.
 */
export const PROFILE_HARNESS_SOURCE =
  "`lane` of a dedicated audio-lane profile plan (config/yue2-memory-profile-plan.json) — a model with" +
  " no image five-rung contract, captured by its own harness (the plan's `harness`), not by an adapter arm";

/**
 * Lanes a dedicated profile harness captures, `lane -> harness` (sc-23001). YuE2 is declared in the
 * closure table (so its records carry the same currency term) but it has no five-rung contract, so no
 * adapter arm can or should serve it; reporting it "uncapturable" would send a reader to adapter work
 * that is not owed. Read from the plan itself, never a hand list.
 */
export function profileHarnessLanes(plans) {
  const lanes = new Map();
  for (const plan of plans) {
    if (typeof plan?.lane !== "string" || typeof plan?.harness !== "string") {
      throw new Error("a profile-harness plan must name its `lane` and `harness`");
    }
    lanes.set(plan.lane, plan.harness);
  }
  return lanes;
}

/**
 * Provenance for the OVERLAY-PROVIDER partition (sc-22738), printed like {@link MARGIN_SOURCE}.
 */
export const OVERLAY_PROVIDER_SOURCE =
  "SHIPPED_CONTROL_WEIGHTS[].engine_id in crates/sceneworks-core/src/control_weights.rs that is not" +
  " a catalog model id — a strict-control overlay of a base entry, so it is a PROVIDER lane and" +
  " never an epic 22723 E1 (model, tier, lane) cell";

/**
 * The strict-control OVERLAY provider ids (sc-22738).
 *
 * A closure lane like `mlx:z_image_turbo_control` names an engine provider that exists only as the
 * strict-control overlay of a base catalog entry: `z_image_turbo` is the manifest model, and the
 * `_control` engine is the same model loaded with a ControlNet attached. It ships no tiered
 * downloads of its own — it is not a manifest model at all — so it can never be one of epic 22723
 * E1's `<modelId>:<tier>:<backend>` cells, and `measure-memory-catalog.mjs --list` correctly never
 * asks about it. Grading such a lane "uncapturable" told the reader an adapter arm was MISSING,
 * which sent them to adapter work for a lane that is out of scope by construction. The declarations
 * must nonetheless STAY: production route currency is graded per (backend, provider), and a control
 * render loads under the `_control` provider id.
 *
 * DERIVED, never hand-kept: the ids come from the production allow-list the render path itself
 * consults (`SHIPPED_CONTROL_WEIGHTS`), minus every id the catalog ships as a model — which is what
 * keeps `sdxl` (a control engine_id AND a manifest model) out of this set. Fails closed: an
 * unparseable or empty table throws rather than yielding an empty partition.
 */
export function shippedControlOverlayProviders(source, manifest, label) {
  const table =
    /pub const SHIPPED_CONTROL_WEIGHTS:\s*&\[ShippedControlWeight\]\s*=\s*&\[([\s\S]*?)\n\];/.exec(
      typeof source === "string" ? source : "",
    );
  if (!table) {
    throw new Error(
      `${label}: SHIPPED_CONTROL_WEIGHTS is no longer a parseable table, so the control-overlay ` +
        "provider partition cannot be derived",
    );
  }
  const engines = new Set([...table[1].matchAll(/engine_id:\s*"([^"]+)"/g)].map((item) => item[1]));
  if (engines.size === 0) {
    throw new Error(`${label}: SHIPPED_CONTROL_WEIGHTS names no engine_id at all`);
  }
  const catalogIds = new Set((manifest?.models ?? []).map((model) => model.id));
  return new Set([...engines].filter((id) => !catalogIds.has(id)).sort());
}

/**
 * The provider closure ledger, validated (sc-17774).
 *
 * Fails closed on a ledger with no revision or an unusable digest.
 */
export function validatedInferenceClosures(body) {
  const closures = JSON.parse(body);
  if (!/^[0-9a-f]{40}$/.test(closures.inferenceRevision ?? "")) {
    throw new Error(
      "config/inference-provider-closures.json must record the full inference revision its " +
        "digests were derived at",
    );
  }
  const digests = new Map();
  for (const [provider, entry] of Object.entries(closures.providers ?? {})) {
    if (!/^[0-9a-f]{64}$/.test(entry.digest ?? "")) {
      throw new Error(`inference closure entry for ${provider} has no usable digest`);
    }
    digests.set(provider, entry.digest);
  }
  // sc-22512: an EMPTY ledger no longer throws. A repo that declares no provider closures is an
  // unmeasured repo, not a broken one — every binding then reads as not-current, which is the
  // conservative estimate. The two throws above stay: they red on data that IS present and is
  // malformed (no 40-hex derivation revision; an entry with no usable 64-hex digest). Carried across
  // sc-22513, which moved this function here out of the memory-matrix generator.
  return digests;
}

/** Provenance for the margin column, printed so a reader can check it rather than trust it. */
export const MARGIN_SOURCE =
  "scripts/derive-ladder-margins.mjs#recaptureSpread (pinned against " +
  "crates/sceneworks-worker/src/ladder_margin_policy.rs by scripts/derive-ladder-margins.test.mjs)";

/**
 * Provenance for the CAPTURE column (sc-18212), printed like {@link MARGIN_SOURCE} so a reader can
 * check the derivation rather than trust it.
 */
export const CAPTURABILITY_SOURCE =
  "registered media routes (routes, feature_routes, transforms) from typed SGA capability exports " +
  "config/engine-capabilities/sga/{macos-mlx,candle-cuda}.json (SW-7069: generic registered-route " +
  "adapters capture every registered generator/feature/transform route)";

export function laneOf(backend, provider) {
  return `${backend}:${provider}`;
}

/**
 * The bounded flagship MLX T2I population (SC-18377/SC-18379), derived from the shipped manifest.
 * A declared `memoryStrategyContract.provider` is authoritative. If the whole contract is absent,
 * the catalog id is the only available candidate identity and deliberately remains visible as an
 * uncovered lane. That fallback is what makes the exact pre-SC-18377 Krea omission detectable.
 */
export function recommendedMlxT2iLanes(manifest) {
  return (manifest?.models ?? [])
    .filter(
      (model) =>
        model.recommended === true &&
        model.type === "image" &&
        model.capabilities?.includes("text_to_image") &&
        model.mlx &&
        typeof model.id === "string",
    )
    .map((model) => {
      const declaredProvider = model.mlx?.memoryStrategyContract?.provider;
      const contractDeclared = typeof declaredProvider === "string";
      const provider = contractDeclared ? declaredProvider : model.id;
      return {
        modelId: model.id,
        provider,
        lane: laneOf("mlx", provider),
        contractDeclared,
        providerSource: contractDeclared ? "memoryStrategyContract.provider" : "model.id fallback",
      };
    })
    .sort((left, right) => left.modelId.localeCompare(right.modelId));
}

/**
 * The provider ids one generic registered-route adapter binary can capture, derived from its
 * typed `sga.capabilities/2` capability export (`routes`, `feature_routes`, `transforms`).
 *
 * `audio_routes` is intentionally excluded because audio models have no five-rung media contract
 * and are captured by dedicated profile harnesses (e.g. YuE2).
 *
 * Fails closed on an unreadable, non-`sga.capabilities/2`, or empty capability export.
 */
export function adapterCapturableProviders(capabilityExport, label = "sga capability export") {
  const parsed =
    typeof capabilityExport === "string"
      ? (() => {
          try {
            return JSON.parse(capabilityExport);
          } catch (error) {
            throw new Error(`${label}: invalid JSON capability export: ${error.message}`);
          }
        })()
      : capabilityExport;
  if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
    throw new Error(`${label}: capability export must be a JSON object`);
  }
  if (parsed.schema_version !== "sga.capabilities/2") {
    throw new Error(
      `${label}: capability export must declare schema_version "sga.capabilities/2", got ${JSON.stringify(parsed.schema_version)}`,
    );
  }
  const providers = new Set();
  for (const section of ["routes", "feature_routes"]) {
    const entries = parsed[section];
    if (entries === undefined) continue;
    if (!entries || typeof entries !== "object" || Array.isArray(entries)) {
      throw new Error(`${label}: capability export section ${section} must be an object`);
    }
    for (const id of Object.keys(entries)) {
      if (id) providers.add(id);
    }
  }
  if (parsed.transforms !== undefined) {
    if (!parsed.transforms || typeof parsed.transforms !== "object" || Array.isArray(parsed.transforms)) {
      throw new Error(`${label}: capability export section transforms must be an object`);
    }
    if (parsed.transforms.image && typeof parsed.transforms.image === "object") {
      for (const id of Object.keys(parsed.transforms.image)) {
        if (id) providers.add(id);
      }
    } else {
      for (const [id, value] of Object.entries(parsed.transforms)) {
        if (id && id !== "audio" && value && typeof value === "object") providers.add(id);
      }
    }
  }
  if (parsed.trainers !== undefined) {
    if (!parsed.trainers || typeof parsed.trainers !== "object" || Array.isArray(parsed.trainers)) {
      throw new Error(`${label}: capability export section trainers must be an object`);
    }
    for (const [id, entry] of Object.entries(parsed.trainers)) {
      if (id && (entry?.modality === "image" || entry?.modality === "video")) {
        providers.add(id);
      }
    }
  }
  if (providers.size === 0) {
    throw new Error(`${label}: capability export lists no capturable media routes`);
  }
  return [...providers].sort();
}

/**
 * Per-lane anchor-plan coverage: `Map<lane, { entries, authoritative }>`.
 *
 * sc-22514: the plan is now one anchor per `<modelId>:<tier>:<backend>` key, so an entry count IS
 * a cell count rather than a grid-row count.
 */
export function planLaneCoverage(plan) {
  const byLane = new Map();
  // An old-shape (`providers` array) plan has no `anchors` object, and `?? {}` would report every
  // lane as having zero planned entries instead of failing.
  if (!plan.anchors) throw new Error("calibration plan is not an anchor plan (no `anchors` object)");
  for (const [key, entry] of Object.entries(plan.anchors)) {
    const backend = key.split(":")[2];
    const provider = entry.provider;
    if (typeof backend !== "string" || !backend || typeof provider !== "string") {
      throw new Error(`anchor-plan entry ${JSON.stringify(key)} names no backend/provider lane`);
    }
    const lane = laneOf(backend, provider);
    if (!byLane.has(lane)) byLane.set(lane, { entries: 0, authoritative: 0 });
    byLane.get(lane).entries += 1;
    if (entry.evidenceScope === "authoritative") byLane.get(lane).authoritative += 1;
  }
  return byLane;
}

/**
 * Which catalog models declare a binding on each lane, for the MODELS column only.
 *
 * A binding is ANY object under a model's `mlx`/`candle` block carrying both `provider` and
 * `inferenceRevision` — the same shape `stampManifest`'s locator pairs on, at any depth, so
 * `turboFit` and `candle.control` are included by construction rather than by enumeration. This is
 * attribution, not population: `manifestBindings` cross-checks the per-lane counts against the
 * locator and throws if the two walks disagree.
 */
export function laneModelAttribution(manifest) {
  const byLane = new Map();
  const visit = (value, lane) => {
    if (Array.isArray(value)) {
      for (const item of value) visit(item, lane);
      return;
    }
    if (value === null || typeof value !== "object") return;
    if (typeof value.provider === "string" && typeof value.inferenceRevision === "string") {
      lane(value.provider);
    }
    for (const child of Object.values(value)) visit(child, lane);
  };
  for (const model of manifest.models ?? []) {
    for (const backend of ["mlx", "candle"]) {
      if (!model[backend]) continue;
      visit(model[backend], (provider) => {
        const key = laneOf(backend, provider);
        if (!byLane.has(key)) byLane.set(key, { models: new Set(), count: 0 });
        byLane.get(key).models.add(model.id);
        byLane.get(key).count += 1;
      });
    }
  }
  return byLane;
}

/**
 * Every manifest closure binding, flattened to `{ lane, modelId, digest }`.
 *
 * The population is `stampManifest`'s — the CI gate's own locator (see the module header for why
 * this file must not re-derive it). Its coverage checks are load-bearing here too: a `skipped`
 * revision or an `orphan` digest means part of the admission surface is invisible, and a report that
 * silently omitted it would understate exactly what it exists to surface.
 */
export function manifestBindings({ manifestBody, manifest }) {
  // The locator is a stamper; it is used here purely as a scanner, so the rewritten body is
  // discarded and the replacement digest is an inert constant that never reaches disk.
  const { located, skipped, orphans } = stampManifest(manifestBody, () => "0".repeat(64));
  if (skipped.length || orphans.length) {
    throw new Error(
      "the manifest closure locator cannot see the whole admission surface, so the stale-lane " +
        `report would understate it:\n  ${[...skipped, ...orphans].join("\n  ")}`,
    );
  }
  const attribution = laneModelAttribution(manifest);
  const counted = new Map();
  for (const binding of located) counted.set(binding.key, (counted.get(binding.key) ?? 0) + 1);
  for (const lane of new Set([...counted.keys(), ...attribution.keys()])) {
    const authoritative = counted.get(lane) ?? 0;
    const attributed = attribution.get(lane)?.count ?? 0;
    if (authoritative !== attributed) {
      throw new Error(
        `manifest binding walks disagree on ${lane}: the locator found ${authoritative}, the parsed ` +
          `attribution found ${attributed}. One of the two is missing a binding shape.`,
      );
    }
  }
  return located.map((binding) => ({
    lane: binding.key,
    modelId: [...(attribution.get(binding.key)?.models ?? [])].sort().join("+") || null,
    digest: binding.digest,
  }));
}

/**
 * Every evidence record, flattened to `{ lane, modelId, digest, eligible }`.
 *
 * `eligible` is `recordsNeedingDigest`'s verdict — the digest backfiller's OWN population predicate,
 * not a re-spelled filter (sc-18252). Only complete/runtime_complete authoritative records ever
 * reach the currency comparison; a fixture, candidate or gated record legitimately carries no
 * closure digest, and counting it as "stale" would both inflate the widened evidence surface and
 * flip a never-captured lane out of the pending-capture list.
 */
export function evidenceBindings(records) {
  const eligible = new Set(recordsNeedingDigest({ records }));
  return records.map((record) => ({
    lane: laneOf(record.backend, record.target?.provider),
    modelId: record.target?.modelId ?? null,
    digest: record.repositories?.inference?.closureDigest ?? null,
    eligible: eligible.has(record),
  }));
}

function tally(items, liveDigest) {
  const stale = items.filter((item) => item.digest !== liveDigest);
  return {
    total: items.length,
    stale: stale.length,
    current: items.length - stale.length,
    staleItems: stale,
  };
}

function shortDigests(items) {
  return [...new Set(items.map((item) => item.digest ?? "(absent)"))]
    .sort()
    .map((digest) => (digest === "(absent)" ? digest : digest.slice(0, 12)));
}

/**
 * Rank stale lanes by impact.
 *
 * The ordering is lexicographic over quantities that are all reported, so a consumer that disagrees
 * with the weighting can re-rank from `--json` rather than being stuck with it:
 *
 *   1. `widenedAdmissionSurface` = stale BINDINGS x the margin the runtime widens them by. Bindings
 *      are the shipped admission surface, so this is production impact and it leads.
 *   2. `widenedEvidenceSurface`  = stale RECORDS x the same margin. Corpus debt: what a re-capture
 *      of this lane would actually have to cover.
 *   3. lane name, so the ordering is total and the output is diffable.
 *
 * Multiplying a count by the margin rather than ranking on the count alone is the "margin-widening
 * impact" the epic asks for: two lanes with equal stale counts are not equally costly when one runs
 * on the MLX margin and the other on candle's, which is 2.5x narrower.
 */
export function rankLanes(lanes) {
  return [...lanes].sort(
    (left, right) =>
      right.impact.widenedAdmissionSurface - left.impact.widenedAdmissionSurface ||
      right.impact.widenedEvidenceSurface - left.impact.widenedEvidenceSurface ||
      left.lane.localeCompare(right.lane),
  );
}

/**
 * Build the report.
 *
 * @param liveDigests    `Map<lane, digest>` from `validatedInferenceClosures`.
 * @param declarations   the `providers` block of the closure config (for the crate pointer).
 * @param records        the evidence bundle's records.
 * @param manifest       the parsed builtin model manifest (model attribution only).
 * @param manifestBody   the raw JSONC body — the authoritative binding population is located in it.
 * @param plan           the parsed calibration plan — planned lanes join the universe (sc-18212).
 * @param adapterSources raw Rust source of the two adapter binaries; capturability is parsed from
 *                       them, so a report built without them refuses rather than guesses.
 */
export function buildStaleLaneReport({
  liveDigests,
  declarations,
  records,
  manifest,
  manifestBody,
  plan,
  capabilityExports,
  adapterSources,
  controlWeightsSource,
  profileHarnessPlans = [],
  meta = {},
}) {
  const exportsByBackend = capabilityExports ?? adapterSources;
  if (!exportsByBackend?.mlx || !exportsByBackend?.candle) {
    throw new Error(
      "buildStaleLaneReport needs both SGA capability exports — capturability cannot be reported without them",
    );
  }
  // Required, not defaulted: an absent source would silently collapse the overlay partition back
  // into "uncapturable", which is the mis-grading sc-22738 removed.
  const overlayProviders = shippedControlOverlayProviders(
    controlWeightsSource,
    manifest,
    SOURCE_PATHS.controlWeights,
  );
  const arms = {
    mlx: adapterCapturableProviders(exportsByBackend.mlx, SOURCE_PATHS.mlxCapabilities),
    candle: adapterCapturableProviders(exportsByBackend.candle, SOURCE_PATHS.candleCapabilities),
  };
  // sc-23001: lanes a dedicated profile harness captures (YuE2). Capturable, but not by an arm.
  const harnesses = profileHarnessLanes(profileHarnessPlans);
  const planCoverage = planLaneCoverage(plan ?? { providers: [] });
  const flagshipCoverage = recommendedMlxT2iLanes(manifest).map((entry) => {
    const declared = liveDigests.has(entry.lane);
    const planned = planCoverage.has(entry.lane);
    const capturable = arms.mlx.includes(entry.provider);
    return {
      ...entry,
      declared,
      planned,
      capturable,
      covered: entry.contractDeclared && declared && planned && capturable,
    };
  });
  const margins = deriveMargins(records);
  const bindings = manifestBindings({ manifestBody, manifest });
  const evidence = evidenceBindings(records);

  const laneFacts = (lane) => {
    const backend = lane.split(":")[0];
    const provider = lane.split(":").slice(1).join(":");
    return {
      backend,
      provider,
      capturable: (arms[backend] ?? []).includes(provider),
      plan: planCoverage.get(lane) ?? { entries: 0, authoritative: 0 },
      laneBindings: bindings.filter((item) => item.lane === lane),
      laneRecords: evidence.filter((item) => item.lane === lane && item.eligible),
      ineligibleRecords: evidence.filter((item) => item.lane === lane && !item.eligible).length,
    };
  };

  const lanes = [];
  for (const [lane, liveDigest] of [...liveDigests].sort(([left], [right]) => left.localeCompare(right))) {
    const { backend, provider, capturable, plan: laneWork, laneBindings, laneRecords, ineligibleRecords } =
      laneFacts(lane);
    const bindingTally = tally(laneBindings, liveDigest);
    const recordTally = tally(laneRecords, liveDigest);
    const backendMargins = margins[backend]?.margins ?? null;
    // A lane the derivation does not model gets no invented margin: the impact terms fall back to
    // the raw counts so the lane still ranks, and the null is visible in the output.
    const recaptureSpread = backendMargins?.recaptureSpread ?? null;
    const weight = recaptureSpread ?? 1;
    const measured = bindingTally.total + recordTally.total > 0;
    const staleCount = bindingTally.stale + recordTally.stale;
    lanes.push({
      lane,
      backend,
      provider,
      declared: true,
      capturable,
      plan: laneWork,
      crate: declarations?.[lane]?.crate ?? null,
      liveDigest,
      liveDigestShort: liveDigest.slice(0, 12),
      capturedDigests: shortDigests([...laneBindings, ...laneRecords]),
      // Measurement status and capturability are orthogonal facts, EXCEPT for the unmeasured case:
      // "unmeasured" (pending capture) is a promise that a capture is possible, so an armless lane
      // gets "uncapturable" instead — the recategorization sc-18212 exists for. A measured armless
      // lane keeps its staleness status (its evidence and margins are real) and carries
      // `capturable: false` alongside.
      status: !measured
        ? capturable
          ? "unmeasured"
          : "uncapturable"
        : staleCount === 0
          ? "current"
          : bindingTally.current + recordTally.current > 0
            ? "partially-stale"
            : "stale",
      models: [
        ...new Set([...laneBindings, ...laneRecords].map((item) => item.modelId).filter(Boolean)),
      ].sort(),
      bindings: { total: bindingTally.total, stale: bindingTally.stale, current: bindingTally.current },
      records: {
        total: recordTally.total,
        stale: recordTally.stale,
        current: recordTally.current,
        ineligible: ineligibleRecords,
      },
      margin: backendMargins
        ? {
            recaptureSpread: backendMargins.recaptureSpread,
            hardFloor: backendMargins.hardFloor,
            source: MARGIN_SOURCE,
          }
        : null,
      impact: {
        widenedAdmissionSurface: bindingTally.stale * weight,
        widenedEvidenceSurface: recordTally.stale * weight,
      },
    });
  }

  // Lanes the plan targets but the closure table never declared (sc-18104 §2d rows one and four).
  // They have no live digest, so nothing about them can be graded for currency — but hiding them
  // reproduced the exact blindness the runbook's §1 warning documents.
  const undeclaredLanes = [...planCoverage.keys()]
    .filter((lane) => !liveDigests.has(lane))
    .sort()
    .map((lane) => {
      const { backend, provider, capturable, plan: laneWork, laneBindings, laneRecords, ineligibleRecords } =
        laneFacts(lane);
      return {
        lane,
        backend,
        provider,
        declared: false,
        capturable,
        plan: laneWork,
        status: "undeclared",
        bindings: { total: laneBindings.length },
        records: { total: laneRecords.length, ineligible: ineligibleRecords },
      };
    });

  const stale = rankLanes(lanes.filter((lane) => lane.status === "stale" || lane.status === "partially-stale"));
  // sc-22738: an OVERLAY-provider lane is reported under its own heading and is NOT "uncapturable".
  // See `shippedControlOverlayProviders` — it is out of the E1 cell universe by construction, not
  // waiting on adapter work, so booking a capture host for it is not the wasted booking the
  // uncapturable heading warns about. Its measurement status (stale / current / unmeasured) is
  // unchanged and it still appears in those partitions, exactly as any other declared lane does.
  const isOverlayLane = (lane) => overlayProviders.has(lane.provider);
  const overlayProviderLanes = [...lanes, ...undeclaredLanes].filter(isOverlayLane);
  // sc-23001: a lane a dedicated profile harness captures is not waiting on adapter work either;
  // it is listed with its harness under its own heading (its `capturable` stays the ADAPTER fact).
  const profileLanes = [...lanes, ...undeclaredLanes]
    .filter((lane) => harnesses.has(lane.lane))
    .map((lane) => ({ ...lane, harness: harnesses.get(lane.lane) }));
  const uncapturable = [...lanes, ...undeclaredLanes].filter(
    (lane) => !lane.capturable && !isOverlayLane(lane) && !harnesses.has(lane.lane),
  );
  return {
    generatedAgainst: {
      inferenceRevision: meta.inferenceRevision ?? null,
      digestVersion: meta.digestVersion ?? null,
      evidenceRecords: records.length,
    },
    marginSource: MARGIN_SOURCE,
    capturability: {
      source: CAPTURABILITY_SOURCE,
      arms,
      uncapturableLanes: uncapturable.map((lane) => lane.lane),
      overlayProviderSource: OVERLAY_PROVIDER_SOURCE,
      overlayProviders: [...overlayProviders],
      overlayProviderLanes: overlayProviderLanes.map((lane) => lane.lane),
      profileHarnessSource: PROFILE_HARNESS_SOURCE,
      profileHarnessLanes: profileLanes.map((lane) => lane.lane),
    },
    flagshipApparatusCoverage: {
      source:
        "recommended:true MLX image manifest entries with text_to_image; declared provider or model.id fallback when the whole contract is absent",
      lanes: flagshipCoverage,
      missingLanes: flagshipCoverage.filter((entry) => !entry.covered).map((entry) => entry.lane),
    },
    totals: {
      declaredLanes: lanes.length,
      staleLanes: stale.length,
      currentLanes: lanes.filter((lane) => lane.status === "current").length,
      unmeasuredLanes: lanes.filter((lane) => lane.status === "unmeasured").length,
      uncapturableLanes: uncapturable.length,
      overlayProviderLanes: overlayProviderLanes.length,
      profileHarnessLanes: profileLanes.length,
      undeclaredLanes: undeclaredLanes.length,
      staleBindings: lanes.reduce((sum, lane) => sum + lane.bindings.stale, 0),
      staleRecords: lanes.reduce((sum, lane) => sum + lane.records.stale, 0),
    },
    staleLanes: stale.map((lane, index) => ({ rank: index + 1, ...lane })),
    currentLanes: lanes.filter((lane) => lane.status === "current"),
    unmeasuredLanes: lanes.filter((lane) => lane.status === "unmeasured"),
    uncapturableLanes: uncapturable,
    overlayProviderLanes,
    profileHarnessLanes: profileLanes,
    undeclaredLanes,
  };
}

export async function loadSources(root = ROOT) {
  const [
    closuresBody,
    evidenceBody,
    manifestBody,
    registryEvidenceBody,
    _cargoBody,
    planBody,
    mlxCapabilitiesBody,
    candleCapabilitiesBody,
    controlWeightsSource,
    yue2ProfilePlanBody,
  ] = await Promise.all(
    Object.values(SOURCE_PATHS).map((relative) => readFile(path.join(root, relative), "utf8")),
  );
  const closures = JSON.parse(closuresBody);
  return {
    liveDigests: validatedInferenceClosures(closuresBody),
    declarations: closures.providers,
    records: JSON.parse(evidenceBody).records,
    manifest: projectBuiltinMemoryEvidence(
      JSON.parse(stripJsoncComments(manifestBody)),
      JSON.parse(registryEvidenceBody),
    ),
    manifestBody: registryEvidenceBody,
    plan: JSON.parse(planBody),
    capabilityExports: {
      mlx: JSON.parse(mlxCapabilitiesBody),
      candle: JSON.parse(candleCapabilitiesBody),
    },
    controlWeightsSource,
    profileHarnessPlans: [JSON.parse(yue2ProfilePlanBody)],
    meta: { inferenceRevision: closures.inferenceRevision, digestVersion: closures.digestVersion },
  };
}

function percent(fraction) {
  return fraction === null || fraction === undefined ? "n/a" : `${(fraction * 100).toFixed(2)}%`;
}

export function formatReport(report) {
  const out = [];
  const meta = report.generatedAgainst;
  out.push(
    `sc-18098 stale-lane report — ${SOURCE_PATHS.closures} @ ` +
      `${meta.inferenceRevision?.slice(0, 8) ?? "(unset)"} (${meta.digestVersion ?? "unversioned"}), ` +
      `${meta.evidenceRecords} evidence records`,
  );
  out.push("");
  out.push(
    "Staleness is a SIGNAL, not a gate (epic 18093 R2/R3). A stale lane keeps serving its measured " +
      "numbers\nbehind the widened margin below; nothing in `npm run check`, `rust:check`, the " +
      "pre-push hook or CI\ndemands a re-capture. This report exists so the debt is visible on " +
      "demand instead of enforced\nper-PR.",
  );
  out.push("");
  const totals = report.totals;
  out.push(
    `${totals.declaredLanes} declared lanes: ${totals.staleLanes} stale, ${totals.currentLanes} current, ` +
      `${totals.unmeasuredLanes} pending capture; ${totals.uncapturableLanes} lanes (declared or ` +
      `planned) have no adapter arm, ${totals.overlayProviderLanes} are strict-control overlay ` +
      `providers outside the E1 cell universe, and ${totals.undeclaredLanes} planned lanes were ` +
      "never declared.",
  );
  out.push(
    `${totals.staleBindings} shipped calibration bindings are serving under a widened margin; ` +
      `${totals.staleRecords} eligible evidence records are stale corpus debt, not runtime inputs.`,
  );
  out.push("");

  if (report.staleLanes.length === 0) {
    out.push("No stale lanes. Every captured lane's closure digest matches the live derivation.");
  } else {
    out.push("STALE LANES, ranked by widened admission surface (stale bindings x recapture spread), then evidence surface:");
    out.push("");
    const header = ["#", "LANE", "BINDINGS", "RECORDS", "RECAPTURE", "IMPACT", "CAPTURE", "MODELS"];
    const rows = report.staleLanes.map((lane) => [
      String(lane.rank),
      lane.lane,
      `${lane.bindings.stale}/${lane.bindings.total}`,
      `${lane.records.stale}/${lane.records.total}`,
      percent(lane.margin?.recaptureSpread ?? null),
      lane.impact.widenedAdmissionSurface.toFixed(3),
      lane.capturable ? "yes" : "NO ARM",
      lane.models.join(", ") || "(none)",
    ]);
    const widths = header.map((_, column) =>
      Math.max(header[column].length, ...rows.map((row) => row[column].length)),
    );
    const line = (row) => row.map((cell, column) => cell.padEnd(widths[column])).join("  ").trimEnd();
    out.push(line(header));
    out.push(widths.map((width) => "-".repeat(width)).join("  "));
    for (const row of rows) out.push(line(row));
    out.push("");
    for (const lane of report.staleLanes) {
      out.push(
        `  ${lane.lane}  crate=${lane.crate ?? "(undeclared)"}  live=${lane.liveDigestShort}  ` +
          `captured=${lane.capturedDigests.join(",")}  status=${lane.status}`,
      );
    }
  }

  if (report.currentLanes.length) {
    out.push("");
    out.push(
      `CURRENT (no widening applied): ${report.currentLanes.map((lane) => lane.lane).join(", ")}`,
    );
  }
  if (report.unmeasuredLanes.length) {
    out.push("");
    out.push(
      "PENDING CAPTURE (declared, adapter arm exists, no measurement yet): " +
        report.unmeasuredLanes
          .map((lane) => `${lane.lane} (${lane.plan.entries} plan entries, ${lane.plan.authoritative} authoritative)`)
          .join(", "),
    );
  }
  if (report.uncapturableLanes.length) {
    out.push("");
    out.push(
      "DECLARED/PLANNED BUT UNCAPTURABLE — no adapter arm can serve these; a capture host booked for",
    );
    out.push(
      "one is wasted (docs/calibration-runbook.md §2c). A declared lane needs adapter work before",
    );
    out.push(
      "measurement; a planned-but-undeclared lane needs both an adapter arm and a closure declaration:",
    );
    for (const lane of report.uncapturableLanes) {
      out.push(
        `  ${lane.lane}  declared=${lane.declared ? "yes" : "NO"}  plan=${lane.plan.entries} entries ` +
          `(${lane.plan.authoritative} authoritative)  bindings=${lane.bindings.total ?? 0} shipped  ` +
          `records=${lane.records.total ?? 0} eligible  status=${lane.status}`,
      );
    }
  }
  if (report.overlayProviderLanes?.length) {
    out.push("");
    out.push(
      "STRICT-CONTROL OVERLAY PROVIDERS — OUT OF THE E1 CELL UNIVERSE, not uncapturable. These lanes",
    );
    out.push(
      "name a ControlNet overlay of a base catalog entry, not a manifest model with tiered downloads,",
    );
    out.push(
      "so `measure-memory-catalog.mjs --list` has no `<modelId>:<tier>:<backend>` cell to ask about and",
    );
    out.push(
      "epic 22723 E1 never claimed one. The declarations STAY: production control renders load under",
    );
    out.push("these provider ids, and their route currency is graded per (backend, provider):");
    for (const lane of report.overlayProviderLanes) {
      out.push(
        `  ${lane.lane}  declared=${lane.declared ? "yes" : "NO"}  adapter=${lane.capturable ? "yes" : "NO ARM"}  ` +
          `plan=${lane.plan.entries} entries  bindings=${lane.bindings.total ?? 0} shipped  ` +
          `records=${lane.records.total ?? 0} eligible  status=${lane.status}`,
      );
    }
    out.push(`  source: ${report.capturability.overlayProviderSource}`);
  }
  if (report.profileHarnessLanes?.length) {
    out.push("");
    out.push(
      "CAPTURED BY A DEDICATED PROFILE HARNESS — not uncapturable. These audio-lane models have no image",
    );
    out.push(
      "five-rung contract, so no adapter arm serves them; their own harness captures and grades them",
    );
    out.push("against the same per-(backend, provider) closure digest:");
    for (const lane of report.profileHarnessLanes) {
      out.push(
        `  ${lane.lane}  declared=${lane.declared ? "yes" : "NO"}  harness=${lane.harness}  ` +
          `status=${lane.status === "uncapturable" ? "pending harness capture" : lane.status}`,
      );
    }
    out.push(`  source: ${report.capturability.profileHarnessSource}`);
  }
  if (report.undeclaredLanes.some((lane) => lane.capturable)) {
    out.push("");
    out.push(
      "PLANNED BUT NEVER DECLARED (adapter arm exists, but no closure entry — a capture cannot derive",
    );
    out.push("a digest, so its evidence could never become current; runbook §2d row four):");
    for (const lane of report.undeclaredLanes.filter((item) => item.capturable)) {
      out.push(
        `  ${lane.lane}  plan=${lane.plan.entries} entries (${lane.plan.authoritative} authoritative)`,
      );
    }
  }
  out.push("");
  out.push("RECOMMENDED MLX T2I APPARATUS COVERAGE (manifest-derived):");
  for (const entry of report.flagshipApparatusCoverage.lanes) {
    out.push(
      `  ${entry.modelId} -> ${entry.lane}  contract=${entry.contractDeclared ? "yes" : "NO"}  ` +
        `closure=${entry.declared ? "yes" : "NO"}  ` +
        `plan=${entry.planned ? "yes" : "NO"}  adapter=${entry.capturable ? "yes" : "NO"}`,
    );
  }
  out.push("");
  out.push(`Margin source: ${report.marginSource}`);
  out.push(`Capturability source: ${report.capturability.source}`);
  out.push(
    `Adapter arms — mlx: ${report.capturability.arms.mlx.join(", ")}; candle: ` +
      `${report.capturability.arms.candle.join(", ")}`,
  );
  return `${out.join("\n")}\n`;
}

async function main(argv = process.argv.slice(2)) {
  const sources = await loadSources();
  const report = buildStaleLaneReport(sources);
  process.stdout.write(argv.includes("--json") ? `${JSON.stringify(report, null, 2)}\n` : formatReport(report));
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  await main().catch((error) => {
    process.stderr.write(`${error?.stack ?? error}\n`);
    process.exitCode = 1;
  });
}
