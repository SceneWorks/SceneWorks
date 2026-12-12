import assert from "node:assert/strict";
import { copyFile, mkdir, mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";

import { digestOccurrences, recordsNeedingDigest } from "./backfill-closure-digests.mjs";
import { deriveMargins } from "./derive-ladder-margins.mjs";
import { PROVIDER_FAMILIES } from "./measure-memory-catalog.mjs";
import { inferencePinFromCargo } from "./inference-closure-digest.mjs";
import {
  CAPTURABILITY_SOURCE,
  MARGIN_SOURCE,
  OVERLAY_PROVIDER_SOURCE,
  PROFILE_HARNESS_SOURCE,
  SOURCE_PATHS,
  shippedControlOverlayProviders,
  adapterCapturableProviders,
  buildStaleLaneReport,
  evidenceBindings,
  formatReport,
  laneModelAttribution,
  loadSources,
  manifestBindings,
  planLaneCoverage,
  rankLanes,
  recommendedMlxT2iLanes,
} from "./stale-lane-report.mjs";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const RUST_POLICY_PATH = path.join(ROOT, "crates", "sceneworks-worker", "src", "ladder_margin_policy.rs");
const MANIFEST_PATH = path.join(ROOT, "config", "manifests", "registry", "evidence.json");

const digest = (seed) => seed.repeat(64).slice(0, 64);
const LIVE_MLX = digest("a");
const LIVE_CANDLE = digest("b");
const OLD = digest("c");
const REVISION = "1".repeat(40);

function binding(provider, closureDigest) {
  return { provider, inferenceRevision: REVISION, inferenceClosureDigest: closureDigest };
}

function record({
  id,
  backend,
  provider,
  modelId,
  closureDigest,
  rung = "resident",
  // Defaults keep fixture records inside `recordsNeedingDigest`'s population (sc-18252): only a
  // complete/runtime_complete authoritative record ever reaches the currency comparison.
  status = "complete",
  evidenceScope = "authoritative",
}) {
  return {
    id,
    backend,
    status,
    evidenceScope,
    target: { modelId, provider, mode: "text_to_image", tier: "q4", overlay: "none", geometry: { height: 1024, width: 1024 } },
    strategy: { rung, parameters: {} },
    repositories: { inference: { closureDigest } },
  };
}

/**
 * A synthetic `sga.capabilities/2` capability export whose registered media routes are exactly
 * `providers` (`routes`, optional `feature_routes`, `transforms`, and `audio_routes`).
 */
function adapterSource(providers, { featureRoutes = [], transforms = [], audioRoutes = [] } = {}) {
  const mapOf = (ids) => Object.fromEntries(ids.map((id) => [id, {}]));
  return {
    schema_version: "sga.capabilities/2",
    routes: mapOf(providers),
    feature_routes: mapOf(featureRoutes),
    transforms: mapOf(transforms),
    audio_routes: mapOf(audioRoutes),
  };
}

/**
 * One ANCHOR plan entry (sc-22514): `<modelId>:<tier>:<backend>` keyed, one per cell. A lane can
 * still carry several entries — one per tier — which is what the per-lane counts below add up.
 */
function planEntry(backend, provider, evidenceScope = "authoritative", tier = "q4") {
  return [`${provider}_model:${tier}:${backend}`, { provider, evidenceScope }];
}

function anchorPlan(...entries) {
  return { anchors: Object.fromEntries(entries) };
}

/**
 * Assemble a fixture whose parsed manifest and raw JSONC body are the SAME object.
 *
 * The body matters: `manifestBindings` locates the binding population with the CI gate's own
 * line-based locator (`backfill-closure-digests.mjs#stampManifest`), so a fixture that supplied only
 * a parsed object would exercise none of it. `JSON.stringify(_, null, 2)` is valid JSONC and puts
 * `"mlx": {` / `"candle": {` at end of line, which is what the locator's backend walk pairs on.
 */
function fixtureFrom({
  models,
  records,
  lanes,
  plan = { anchors: {} },
  // Every provider the fixtures declare has an arm BY DEFAULT, so pre-sc-18212 expectations (an
  // unmeasured lane is "pending capture") keep holding; capturability tests override these.
  adapterSources = { mlx: adapterSource(["alpha"]), candle: adapterSource(["beta", "gamma"]) },
  // sc-22738: the strict-control overlay partition is derived from this table. The fixture default
  // declares one overlay id no fixture lane uses, so the partition is empty here and the pre-sc-22738
  // expectations (an armless lane is "uncapturable") keep holding; overlay tests override it.
  controlWeightsSource = controlWeightsSourceFor(["fixture_only_control"]),
}) {
  return {
    liveDigests: new Map(lanes),
    declarations: Object.fromEntries(
      lanes.map(([lane]) => [lane, { crate: `crates/${lane.replace(":", "-")}` }]),
    ),
    records,
    manifest: { models },
    manifestBody: JSON.stringify({ models }, null, 2),
    plan,
    adapterSources,
    controlWeightsSource,
  };
}

/** A `SHIPPED_CONTROL_WEIGHTS` table in the exact shape `shippedControlOverlayProviders` parses. */
function controlWeightsSourceFor(engineIds) {
  return [
    "pub const SHIPPED_CONTROL_WEIGHTS: &[ShippedControlWeight] = &[",
    ...engineIds.map(
      (id) =>
        `    ShippedControlWeight { engine_id: "${id}", repo: "org/repo", file: "f.safetensors", revision: "0" },`,
    ),
    "];",
  ].join("\n");
}

/**
 * Two lanes, one per backend, both fully stale — with MORE stale bindings on candle than on mlx.
 *
 * That inversion is the point: ranked on stale-binding COUNT alone candle would lead; ranked on the
 * margin the runtime actually widens each lane by (mlx 5% vs candle 2%), mlx leads. Any future
 * ranking that drops the margin term reds `ranking weighs the margin, not just the count`.
 */
function twoLaneFixture({
  mlxBindings = [OLD, OLD, OLD],
  candleBindings = [OLD, OLD, OLD, OLD, OLD],
  mlxRecords = [OLD, OLD],
  candleRecords = [OLD],
  extraModels = [],
  extraLanes = [],
  extraRecords = [],
  ...rest
} = {}) {
  return fixtureFrom({
    ...rest,
    models: [
      { id: "alpha_model", mlx: { calibrations: mlxBindings.map((item) => binding("alpha", item)) } },
      { id: "beta_model", candle: { calibrations: candleBindings.map((item) => binding("beta", item)) } },
      ...extraModels,
    ],
    records: [
      ...mlxRecords.map((item, index) =>
        record({
          id: `r-mlx-${index}`,
          backend: "mlx",
          provider: "alpha",
          modelId: "alpha_model",
          closureDigest: item,
          rung: index ? "bounded_decode" : "resident",
        }),
      ),
      ...candleRecords.map((item, index) =>
        record({ id: `r-candle-${index}`, backend: "candle", provider: "beta", modelId: "beta_model", closureDigest: item }),
      ),
      ...extraRecords,
    ],
    lanes: [["mlx:alpha", LIVE_MLX], ["candle:beta", LIVE_CANDLE], ...extraLanes],
  });
}

test("a lane whose captured digest differs from the live one is reported stale", () => {
  const report = buildStaleLaneReport(twoLaneFixture());
  assert.deepEqual(report.staleLanes.map((lane) => lane.lane).sort(), ["candle:beta", "mlx:alpha"]);
  assert.equal(report.totals.staleLanes, 2);
  assert.equal(report.totals.staleBindings, 8);
  assert.equal(report.totals.staleRecords, 3);
  assert.ok(report.staleLanes.every((lane) => lane.status === "stale"));
});

test("a lane whose captured digest matches the live one is current, and is not ranked", () => {
  const report = buildStaleLaneReport(
    twoLaneFixture({ mlxBindings: [LIVE_MLX, LIVE_MLX, LIVE_MLX], mlxRecords: [LIVE_MLX, LIVE_MLX] }),
  );
  assert.deepEqual(report.staleLanes.map((lane) => lane.lane), ["candle:beta"]);
  assert.deepEqual(report.currentLanes.map((lane) => lane.lane), ["mlx:alpha"]);
  assert.equal(report.totals.staleBindings, 5);
  assert.equal(report.totals.staleRecords, 1);
});

test("a lane with a mixture is partially-stale, and only the stale half counts as impact", () => {
  const report = buildStaleLaneReport(
    twoLaneFixture({ mlxBindings: [LIVE_MLX, OLD, OLD], mlxRecords: [LIVE_MLX, OLD] }),
  );
  const mlx = report.staleLanes.find((lane) => lane.lane === "mlx:alpha");
  assert.equal(mlx.status, "partially-stale");
  assert.deepEqual(mlx.bindings, { total: 3, stale: 2, current: 1 });
  assert.deepEqual(mlx.records, { total: 2, stale: 1, current: 1, ineligible: 0 });
});

test("a declared lane with no measurement is unmeasured, never stale", () => {
  const report = buildStaleLaneReport(twoLaneFixture({ extraLanes: [["candle:gamma", digest("d")]] }));
  assert.deepEqual(report.unmeasuredLanes.map((lane) => lane.lane), ["candle:gamma"]);
  assert.ok(!report.staleLanes.some((lane) => lane.lane === "candle:gamma"));
  assert.equal(report.totals.unmeasuredLanes, 1);
  assert.equal(report.totals.declaredLanes, 3);
});

test("recommended MLX T2I coverage detects a missing whole contract and every apparatus gate", () => {
  const model = {
    id: "flagship",
    recommended: true,
    type: "image",
    capabilities: ["text_to_image"],
    mlx: { memoryStrategyContract: { provider: "alpha" } },
  };
  assert.deepEqual(recommendedMlxT2iLanes({ models: [model] }), [
    {
      modelId: "flagship",
      provider: "alpha",
      lane: "mlx:alpha",
      contractDeclared: true,
      providerSource: "memoryStrategyContract.provider",
    },
  ]);
  const complete = fixtureFrom({
    models: [model],
    records: [],
    lanes: [["mlx:alpha", LIVE_MLX]],
    plan: anchorPlan(planEntry("mlx", "alpha")),
    adapterSources: { mlx: adapterSource(["alpha"]), candle: adapterSource(["beta"]) },
  });
  assert.deepEqual(buildStaleLaneReport(complete).flagshipApparatusCoverage.missingLanes, []);

  const contractlessModel = structuredClone(model);
  delete contractlessModel.mlx.memoryStrategyContract;
  const withoutWholeContract = {
    ...complete,
    manifest: { models: [contractlessModel] },
  };
  const missingContractCoverage = buildStaleLaneReport(withoutWholeContract)
    .flagshipApparatusCoverage;
  assert.deepEqual(missingContractCoverage.missingLanes, ["mlx:flagship"]);
  assert.deepEqual(missingContractCoverage.lanes, [
    {
      modelId: "flagship",
      provider: "flagship",
      lane: "mlx:flagship",
      contractDeclared: false,
      providerSource: "model.id fallback",
      declared: false,
      planned: false,
      capturable: false,
      covered: false,
    },
  ]);

  const withoutDeclaration = { ...complete, liveDigests: new Map(), declarations: {} };
  const withoutPlan = { ...complete, plan: { anchors: {} } };
  const withoutArm = {
    ...complete,
    adapterSources: { ...complete.adapterSources, mlx: adapterSource(["other"]) },
  };
  for (const fixture of [withoutDeclaration, withoutPlan, withoutArm]) {
    const coverage = buildStaleLaneReport(fixture).flagshipApparatusCoverage;
    assert.deepEqual(coverage.missingLanes, ["mlx:alpha"]);
    assert.equal(coverage.lanes[0].covered, false);
  }
});

test("a whole-block fit outside calibrations[] is a binding, not an unmeasured lane", () => {
  // The regression this test exists to prevent. `turboFit` and `candle.control` carry
  // `provider`/`inferenceRevision`/`inferenceClosureDigest` directly on the block, outside any
  // `calibrations[]` array, and the worker reads them (`vram_gate.rs`, `krea_control_fit.rs`). The
  // first version of this report walked `calibrations[]` and printed both of their lanes as
  // "declared but never captured" while they were stale production bindings — reopening in a new
  // file exactly the hole sc-17989 closed.
  const report = buildStaleLaneReport(
    twoLaneFixture({
      extraModels: [{ id: "gamma_model", candle: { turboFit: binding("gamma", OLD) } }],
      extraLanes: [["candle:gamma", LIVE_CANDLE]],
    }),
  );
  const gamma = report.staleLanes.find((lane) => lane.lane === "candle:gamma");
  assert.ok(gamma, "the whole-block fit's lane must be reported stale, not unmeasured");
  assert.deepEqual(gamma.bindings, { total: 1, stale: 1, current: 0 });
  assert.deepEqual(gamma.records, { total: 0, stale: 0, current: 0, ineligible: 0 });
  assert.deepEqual(report.unmeasuredLanes, []);
  assert.deepEqual(gamma.models, ["gamma_model"]);
});

test("the located population and the parsed attribution must agree, or the report refuses", () => {
  // The attribution walk feeds only the MODELS column, but a silent disagreement with the locator
  // would mean one of the two cannot see a binding shape. Simulated by handing `manifest` a model
  // the raw body does not contain.
  const fixture = twoLaneFixture();
  fixture.manifest.models.push({ id: "ghost_model", candle: { calibrations: [binding("ghost", OLD)] } });
  assert.throws(
    () => buildStaleLaneReport(fixture),
    /manifest binding walks disagree on candle:ghost: the locator found 0, the parsed attribution found 1/,
  );
});

test("ranking weighs the margin, not just the count", () => {
  const report = buildStaleLaneReport(twoLaneFixture());
  // candle has 5 stale bindings to mlx's 3, so a count-only ranking would put candle first.
  const [first, second] = report.staleLanes;
  assert.equal(first.lane, "mlx:alpha", "the wider-margin lane outranks a larger candle lane");
  assert.equal(second.lane, "candle:beta");
  assert.equal(first.rank, 1);
  assert.equal(second.rank, 2);
  assert.equal(first.impact.widenedAdmissionSurface, 3 * first.margin.recaptureSpread);
  assert.equal(second.impact.widenedAdmissionSurface, 5 * second.margin.recaptureSpread);
  assert.ok(first.impact.widenedAdmissionSurface > second.impact.widenedAdmissionSurface);
});

test("equal admission surface falls through to evidence surface, then to the lane name", () => {
  const margin = 0.05;
  const lane = (name, bindings, records) => ({
    lane: name,
    impact: { widenedAdmissionSurface: bindings * margin, widenedEvidenceSurface: records * margin },
  });
  assert.deepEqual(
    rankLanes([lane("mlx:b", 2, 1), lane("mlx:a", 2, 1), lane("mlx:c", 2, 9)]).map((item) => item.lane),
    ["mlx:c", "mlx:a", "mlx:b"],
  );
});

test("the lane key carries the backend, so one provider id on two backends stays two lanes", () => {
  const models = [
    {
      id: "krea_2_turbo",
      mlx: { calibrations: [binding("krea_2_turbo_control", OLD)] },
      candle: { control: binding("krea_2_turbo_control", OLD) },
    },
  ];
  const bindings = manifestBindings({
    manifest: { models },
    manifestBody: JSON.stringify({ models }, null, 2),
  });
  assert.deepEqual(bindings.map((item) => item.lane).sort(), [
    "candle:krea_2_turbo_control",
    "mlx:krea_2_turbo_control",
  ]);
  assert.deepEqual(
    [...laneModelAttribution({ models }).keys()].sort(),
    ["candle:krea_2_turbo_control", "mlx:krea_2_turbo_control"],
  );
  assert.deepEqual(
    evidenceBindings([
      record({ id: "x", backend: "candle", provider: "krea_2_turbo_control", modelId: "krea_2_turbo", closureDigest: OLD }),
    ]).map((item) => item.lane),
    ["candle:krea_2_turbo_control"],
  );
});

test("a record that carries no captured digest at all counts as stale, never as current", () => {
  const fixture = twoLaneFixture();
  delete fixture.records[0].repositories.inference.closureDigest;
  const report = buildStaleLaneReport(fixture);
  const mlx = report.staleLanes.find((lane) => lane.lane === "mlx:alpha");
  assert.equal(mlx.records.stale, 2);
  assert.ok(mlx.capturedDigests.includes("(absent)"));
});

test("the margin column is the derivation's, not a literal in this script", async () => {
  const fixture = twoLaneFixture();
  const report = buildStaleLaneReport(fixture);
  const derived = deriveMargins(fixture.records);
  for (const lane of report.staleLanes) {
    assert.equal(lane.margin.recaptureSpread, derived[lane.backend].margins.recaptureSpread);
  }
  // No margin literal may be reintroduced here: a hardcoded copy is exactly how this column would
  // drift away from the runtime it claims to describe.
  const source = await readFile(path.join(ROOT, "scripts", "stale-lane-report.mjs"), "utf8");
  const code = source.replace(/\/\*[\s\S]*?\*\/|(^|\s)\/\/.*$/gm, "");
  assert.equal(code.match(/0\.0[0-9]+/g), null, "no margin-shaped literal in the report's code");
});

test("the located binding population covers every closure digest the manifest carries", async () => {
  // Derived from the manifest, not pinned to a number: a NEW whole-block fit lands as one more
  // `inferenceClosureDigest` occurrence, and a population walk that cannot see it reds here. A
  // `calibrations[]`-only walk fails this by two on the shipped manifest.
  // The occurrence count comes from `digestOccurrences` — the SAME comment-excluding scan the
  // locator's own orphan check consumes — not a resembling regex over the raw body (sc-18208). The
  // manifest is JSONC and narrates digest provenance in prose, so a raw-body regex also counts a
  // digest shape quoted inside a `//` comment and would false-red this check the day one lands.
  const manifestBody = await readFile(MANIFEST_PATH, "utf8");
  const { manifest } = await loadSources();
  const located = manifestBindings({ manifestBody, manifest });
  const occurrences = digestOccurrences(manifestBody.split("\n")).length;
  // sc-22512 / E8: no `occurrences > 0` guard. "The manifest carries closure digests at all" reds
  // on a lane's declaration being ABSENT, which measurement absence is allowed to be. The
  // derivation below is the real question and holds at zero as well as at forty.
  assert.equal(located.length, occurrences, "every manifest closure digest is in the population");
  assert.ok(located.every((item) => /^(mlx|candle):.+/.test(item.lane)));
  assert.ok(located.every((item) => item.digest === null || /^[0-9a-f]{64}$/.test(item.digest)));
});

test("a digest shape quoted in a // comment is not part of the population, nor of the derived count", () => {
  // Regression guard for the sc-18208 fix above. The commented copy of the binding shape must be
  // invisible to BOTH sides of the coverage equation: the locator (which would otherwise report an
  // orphan and refuse) and the occurrence count (which would otherwise exceed the population and
  // false-red the coverage test on a perfectly healthy manifest).
  const models = [{ id: "alpha_model", mlx: { calibrations: [binding("alpha", OLD)] } }];
  const body = JSON.stringify({ models }, null, 2);
  const commented =
    `// provenance prose quoting the shape: "inferenceClosureDigest": "${digest("f")}"\n${body}`;

  assert.equal(digestOccurrences(commented.split("\n")).length, 1, "the commented digest is not counted");
  const located = manifestBindings({ manifestBody: commented, manifest: { models } });
  assert.equal(located.length, digestOccurrences(commented.split("\n")).length);
  assert.deepEqual(located.map((item) => item.digest), [OLD]);

  // The exact hazard the raw-body regex had: it sees 2 where the gate's own predicate sees 1.
  const naive = [...commented.matchAll(/"inferenceClosureDigest":\s*"[0-9a-f]{64}"/g)].length;
  assert.equal(naive, 2, "a resembling raw-body regex DOES count the commented digest");
});

test("the real corpus reports the margins the worker actually applies", async () => {
  const report = buildStaleLaneReport(await loadSources());
  const rust = {};
  for (const match of (await readFile(RUST_POLICY_PATH, "utf8")).matchAll(
    /pub const ([A-Z0-9_]+): f64 = ([0-9.]+);/g,
  )) {
    rust[match[1]] = Number(match[2]);
  }
  const expected = {
    mlx: rust.MLX_RECAPTURE_SPREAD,
    candle: rust.CANDLE_RECAPTURE_SPREAD,
  };
  assert.ok(expected.mlx > 0 && expected.candle > 0, "the Rust policy constants parsed");
  for (const lane of [...report.staleLanes, ...report.currentLanes]) {
    assert.equal(lane.margin.recaptureSpread, expected[lane.backend], lane.lane);
  }
});

// An old-shape (`providers` array) plan has no `anchors` object; `?? {}` used to report every lane
// as having zero planned entries, which reads exactly like a plan that genuinely covers nothing.
test("planLaneCoverage refuses an old-shape plan instead of reporting zero coverage", () => {
  const anchorPlan = {
    anchors: { "krea_2_turbo:q4:mlx": { provider: "krea_2_turbo", evidenceScope: "authoritative" } },
  };
  assert.equal(planLaneCoverage(anchorPlan).get("mlx:krea_2_turbo").entries, 1);
  assert.throws(
    () => planLaneCoverage({ providers: [{ backend: "mlx", provider: "krea_2_turbo" }] }),
    /calibration plan is not an anchor plan/,
  );
});

test("the real corpus report is internally consistent, whatever the corpus currently is", async () => {
  // INVARIANTS ONLY — deliberately no snapshot of how stale the corpus happens to be today. This
  // file runs in `npm run check` on every PR, so a pin like "0 lanes are current" or "qwen ranks
  // first" would red the moment someone lands a re-capture: the reverse-direction friction epic
  // 18093 exists to remove, installed by the very report that surfaces it. The ones that already
  // exist elsewhere are recorded on sc-18104; this must not add another.
  const sources = await loadSources();
  const report = buildStaleLaneReport(sources);
  const flagshipPlan = planLaneCoverage(sources.plan);
  for (const lane of report.flagshipApparatusCoverage.lanes) {
    assert.equal(lane.declared, sources.liveDigests.has(lane.lane), `${lane.lane} closure gate`);
    assert.equal(lane.planned, flagshipPlan.has(lane.lane), `${lane.lane} plan gate`);
    assert.equal(
      lane.capturable,
      report.capturability.arms.mlx.includes(lane.provider),
      `${lane.lane} adapter gate`,
    );
    assert.equal(
      lane.covered,
      lane.contractDeclared && lane.declared && lane.planned && lane.capturable,
      lane.lane,
    );
  }
  assert.deepEqual(
    report.flagshipApparatusCoverage.missingLanes,
    report.flagshipApparatusCoverage.lanes
      .filter((lane) => !lane.covered)
      .map((lane) => lane.lane),
    "the real flagship omission list must be derived from the same three gates",
  );
  // sc-22512 / E8: the frozen ["mlx:krea_2_turbo","mlx:sdxl","mlx:z_image_turbo"] roster and the
  // `missingLanes deepEqual []` completeness pin were removed. The first is an exact expected set —
  // it reds when the recommended census gains or loses a member. The second reds when a lane has no
  // closure declaration, no plan entry, or no capture arm; that is measurement apparatus being
  // ABSENT, which E8 forbids CI from failing on. The derivation directly above (missingLanes is
  // exactly the not-covered lanes, computed from the same three gates) is unchanged and still
  // grades the data that IS present.
  // Declared+unmeasured+armless lanes live ONLY in `uncapturableLanes` (status "uncapturable") —
  // or, since sc-22738, in `overlayProviderLanes` when the provider is a strict-control overlay,
  // which is a SCOPE partition rather than an adapter-work one — or, since sc-23001, in
  // `profileHarnessLanes` when a dedicated profile harness (YuE2) captures the lane. Measured armless
  // lanes stay in the staleness partition and appear in one of those lists as a second,
  // cross-cutting membership.
  const armless = [
    ...report.uncapturableLanes,
    ...report.overlayProviderLanes,
    ...report.profileHarnessLanes,
  ].filter((lane) => lane.status === "uncapturable");
  const all = [
    ...report.staleLanes,
    ...report.currentLanes,
    ...report.unmeasuredLanes,
    ...armless,
  ];
  const universe = [...all, ...report.undeclaredLanes];
  assert.equal(
    new Set(all.map((lane) => lane.lane)).size,
    all.length,
    "the four measurement partitions are disjoint",
  );

  assert.equal(all.length, report.totals.declaredLanes);
  assert.equal(all.length, sources.liveDigests.size);
  assert.equal(
    report.totals.declaredLanes,
    report.totals.staleLanes +
      report.totals.currentLanes +
      report.totals.unmeasuredLanes +
      armless.length,
  );
  assert.equal(report.totals.staleBindings, all.reduce((sum, lane) => sum + lane.bindings.stale, 0));
  assert.equal(report.totals.staleRecords, all.reduce((sum, lane) => sum + lane.records.stale, 0));
  const eligibleRecords = recordsNeedingDigest({ records: sources.records }).length;
  assert.equal(
    universe.reduce((sum, lane) => sum + lane.records.total, 0),
    eligibleRecords,
    "every digest-eligible evidence record is attributed to exactly one lane",
  );
  assert.equal(
    universe.reduce((sum, lane) => sum + lane.records.ineligible, 0),
    sources.records.length - eligibleRecords,
    "every non-eligible record is attributed too, outside the currency tallies",
  );
  assert.equal(
    universe.reduce((sum, lane) => sum + lane.bindings.total, 0),
    manifestBindings(sources).length,
    "every manifest binding is attributed to exactly one lane",
  );

  for (const lane of all) {
    assert.match(lane.liveDigest, /^[0-9a-f]{64}$/, lane.lane);
    assert.ok(lane.crate, `${lane.lane} resolves its declared crate`);
    assert.ok(lane.margin, `${lane.lane} carries a margin`);
    assert.equal(lane.bindings.stale + lane.bindings.current, lane.bindings.total, lane.lane);
    assert.equal(lane.records.stale + lane.records.current, lane.records.total, lane.lane);
  }

  // Capturability coherence: the per-lane flag IS the derived arms table, everywhere, and the
  // cross-cutting list is exactly the flagged lanes. `unmeasuredLanes` may promise a capture only
  // for lanes an adapter arm can actually serve — the sc-18212 defect was `candle:z_image`
  // (declared, 90 plan entries, no arm) printing as pending measurement work.
  assert.ok(report.capturability.arms.mlx.length > 0, "the mlx adapter dispatch parsed");
  assert.ok(report.capturability.arms.candle.length > 0, "the candle adapter dispatch parsed");
  for (const lane of universe) {
    assert.equal(
      lane.capturable,
      report.capturability.arms[lane.backend].includes(lane.provider),
      `${lane.lane} capturable flag matches the parsed adapter arms`,
    );
  }
  // sc-22738: the armless population splits in two. A strict-control overlay provider is reported
  // as out of the E1 cell universe rather than as adapter work, and the two lists together are
  // still exactly the lanes with no arm — nothing may fall out of both.
  // sc-23001: and a third, profile-harness lanes (YuE2), captured by their own harness.
  const overlayLanes = new Set(report.capturability.overlayProviderLanes);
  const harnessLanes = new Set(report.capturability.profileHarnessLanes);
  assert.deepEqual(
    universe
      .filter((lane) => !lane.capturable && !overlayLanes.has(lane.lane) && !harnessLanes.has(lane.lane))
      .map((lane) => lane.lane)
      .sort(),
    [...report.capturability.uncapturableLanes].sort(),
    "the uncapturable list is exactly the armless lanes that are neither overlay nor harness lanes",
  );
  assert.deepEqual(
    report.overlayProviderLanes.map((lane) => lane.lane).sort(),
    [...overlayLanes].sort(),
    "the overlay-lane objects and the cross-cutting id list agree",
  );
  assert.deepEqual(
    universe.filter((lane) => !lane.capturable).map((lane) => lane.lane).sort(),
    [
      ...new Set([
        ...report.capturability.uncapturableLanes,
        ...universe.filter((lane) => !lane.capturable && overlayLanes.has(lane.lane)).map((lane) => lane.lane),
        ...universe.filter((lane) => !lane.capturable && harnessLanes.has(lane.lane)).map((lane) => lane.lane),
      ]),
    ].sort(),
    "every armless lane is reported under exactly one of the three headings",
  );
  for (const lane of report.unmeasuredLanes) {
    assert.ok(lane.capturable, `${lane.lane} is pending capture, so an adapter arm must exist`);
  }
  for (const lane of report.uncapturableLanes) {
    assert.equal(lane.capturable, false, lane.lane);
    if (lane.status === "uncapturable") {
      assert.equal(lane.bindings.total + lane.records.total, 0, `${lane.lane} is unmeasured`);
    }
  }
  // Every planned lane is somewhere in the report: the pre-sc-18212 report enumerated declared
  // lanes only, so a planned-but-undeclared lane (candle:qwen_image_edit, sc-18104 §2d) was
  // invisible in exactly the view an operator books capture hosts from.
  const reported = new Set(universe.map((lane) => lane.lane));
  for (const lane of planLaneCoverage(sources.plan).keys()) {
    assert.ok(reported.has(lane), `planned lane ${lane} appears in the report`);
  }
  for (const lane of report.undeclaredLanes) {
    assert.equal(lane.declared, false, lane.lane);
    assert.ok(lane.plan.entries > 0, `${lane.lane} is only in the universe because the plan names it`);
  }
  for (const lane of report.staleLanes) {
    assert.ok(["stale", "partially-stale"].includes(lane.status), lane.lane);
    assert.ok(lane.bindings.stale + lane.records.stale > 0, `${lane.lane} is ranked for a reason`);
    assert.ok(lane.models.length, `${lane.lane} names the models it affects`);
    if (lane.status === "stale") {
      assert.ok(
        !lane.capturedDigests.includes(lane.liveDigestShort),
        `${lane.lane} is fully stale, so no captured digest may equal the live one`,
      );
    }
  }
  for (const lane of report.currentLanes) {
    assert.equal(lane.bindings.stale + lane.records.stale, 0, lane.lane);
    assert.ok(lane.bindings.total + lane.records.total > 0, `${lane.lane} is current because it was measured`);
  }
  // The POSITIVE form of the classification check. Asserting "unmeasured lanes have 0 bindings"
  // instead passed happily while the population walk was blind to whole-block fits — it was a
  // consequence of the bug, not a check on it.
  const bound = new Set(manifestBindings(sources).map((item) => item.lane));
  const measured = new Set(
    // The gate's own population (sc-18252): a fixture/candidate record measures nothing that the
    // currency comparison would ever see, so it must not disqualify a lane from "unmeasured".
    recordsNeedingDigest({ records: sources.records }).map(
      (item) => `${item.backend}:${item.target.provider}`,
    ),
  );
  for (const lane of report.unmeasuredLanes) {
    assert.ok(!bound.has(lane.lane), `${lane.lane} has a manifest binding, so it is not unmeasured`);
    assert.ok(!measured.has(lane.lane), `${lane.lane} has evidence records, so it is not unmeasured`);
  }
  // Ranking is monotone in the declared primary key.
  const surfaces = report.staleLanes.map((lane) => lane.impact.widenedAdmissionSurface);
  assert.deepEqual(surfaces, [...surfaces].sort((left, right) => right - left));
});

test("the human report names the ranked lanes, the widening, and its provenance", () => {
  const text = formatReport(buildStaleLaneReport(twoLaneFixture()));
  assert.match(text, /Staleness is a SIGNAL, not a gate/);
  assert.match(text, /1\s+mlx:alpha/);
  assert.match(text, /2\s+candle:beta/);
  assert.match(text, /5\.00%/);
  assert.match(text, /2\.00%/);
  assert.ok(text.includes(MARGIN_SOURCE));
});

test("a closure table derived at an older pin still grades, but a malformed one does not", async (t) => {
  // Same predicate the matrix generator uses (`validatedInferenceClosures`), exercised THROUGH the
  // report's own loader.
  //
  // The table's `inferenceRevision` is the revision its digests were DERIVED at, not an assertion
  // about the live pin, so a table derived at an older pin must still load. Requiring the two to be
  // equal made re-deriving mandatory on every pin bump, and because `core-llm` and `gen-core` are in
  // every provider's closure a re-derivation moves every digest at once: on f32fce06 -> 857f2454 all
  // 17 lanes demoted, solely because `core-llm` gained a `starvector` module. Grading currency
  // against the digests themselves is the point of the report; the pin is not an input to it.
  //
  // sc-18252: the first version of this test only compared two files to each other and never called
  // the report, so replacing the `validatedInferenceClosures` call inside `loadSources` with a raw
  // `closures.providers` read kept every test green (mutation-verified). The refusals below are
  // therefore driven through `loadSources`, and each one is a property a raw `.providers` read would
  // NOT have: a malformed revision and an unusable digest — both MALFORMED-PRESENT data.
  //
  // sc-22512 / E8: the third refusal, an EMPTY provider table, is gone. A repo that declares no
  // provider closures is an unmeasured repo, not a broken one; every binding then reads as
  // not-current, which is the conservative estimate. `validatedInferenceClosures` no longer throws
  // for it, so asserting the rejection here would have re-installed the gate from the test side.
  const closures = JSON.parse(
    await readFile(path.join(ROOT, "config", "inference-provider-closures.json"), "utf8"),
  );
  const scratch = await mkdtemp(path.join(os.tmpdir(), "stale-lane-pin-"));
  t.after(() => rm(scratch, { recursive: true, force: true }));
  for (const relative of Object.values(SOURCE_PATHS)) {
    await mkdir(path.dirname(path.join(scratch, relative)), { recursive: true });
    await copyFile(path.join(ROOT, relative), path.join(scratch, relative));
  }
  const writeClosures = (value) =>
    writeFile(path.join(scratch, SOURCE_PATHS.closures), JSON.stringify(value, null, 2));

  // The untampered copy loads and builds — so every refusal below is the tampering, nothing else.
  buildStaleLaneReport(await loadSources(scratch));

  // THE REGRESSION GUARD. A table derived at a different revision than Cargo pins is legal, and it
  // grades exactly the same lanes: the digests did not move, so neither did anyone's currency.
  const before = buildStaleLaneReport(await loadSources(scratch));
  await writeClosures({ ...closures, inferenceRevision: "f".repeat(40) });
  const after = buildStaleLaneReport(await loadSources(scratch));
  assert.deepEqual(after.lanes, before.lanes, "re-keying the table must not move a single lane");

  await writeClosures({ ...closures, inferenceRevision: "not-a-revision" });
  await assert.rejects(loadSources(scratch), /must record the full inference revision/);

  const [firstLane] = Object.keys(closures.providers);
  await writeClosures({
    ...closures,
    providers: { ...closures.providers, [firstLane]: { ...closures.providers[firstLane], digest: "nope" } },
  });
  await assert.rejects(loadSources(scratch), /has no usable digest/);

  // And the absence case is HANDLED, not refused: an empty provider table loads, and every lane
  // simply grades as undeclared rather than the report failing to build.
  await writeClosures({ ...closures, providers: {} });
  const empty = buildStaleLaneReport(await loadSources(scratch));
  assert.equal(empty.totals.declaredLanes, 0, "no declarations is a report, not a refusal");
});

test("capturability is derived from typed sga.capabilities/2 media routes (excluding audio_routes)", () => {
  const capability = adapterSource(["alpha", "zeta"], {
    featureRoutes: ["beta_control"],
    transforms: ["gamma_upscale"],
    audioRoutes: ["yue2"],
  });
  assert.deepEqual(
    adapterCapturableProviders(capability, "synthetic"),
    ["alpha", "beta_control", "gamma_upscale", "zeta"],
  );
  assert.deepEqual(
    adapterCapturableProviders(JSON.stringify(capability), "synthetic"),
    ["alpha", "beta_control", "gamma_upscale", "zeta"],
  );
});

test("both shipped SGA capability exports expose registered media routes for the generic adapters", async () => {
  for (const relative of [SOURCE_PATHS.mlxCapabilities, SOURCE_PATHS.candleCapabilities]) {
    const raw = await readFile(path.join(ROOT, relative), "utf8");
    const providers = adapterCapturableProviders(raw, relative);
    assert.ok(providers.length > 20, `${relative} exposes ${providers.length} capturable routes`);
  }
  const candle = adapterCapturableProviders(
    await readFile(path.join(ROOT, SOURCE_PATHS.candleCapabilities), "utf8"),
    SOURCE_PATHS.candleCapabilities,
  );
  for (const provider of ["ltx_2_3_distilled", "minimax_h3", "sensenova_u1_8b", "sensenova_u1_8b_fast"]) {
    assert.ok(candle.includes(provider), `candle-cuda.json registers ${provider}`);
  }
});

test("malformed or empty capability exports fail closed, never yielding an empty capturable set", () => {
  assert.throws(
    () => adapterCapturableProviders("not json", "synthetic"),
    /invalid JSON capability export/,
  );
  assert.throws(
    () => adapterCapturableProviders({ schema_version: "legacy/1", routes: { alpha: {} } }, "synthetic"),
    /sga\.capabilities\/2/,
  );
  assert.throws(
    () => adapterCapturableProviders({ schema_version: "sga.capabilities/2", routes: {} }, "synthetic"),
    /lists no capturable media routes/,
  );
  assert.throws(
    () => buildStaleLaneReport({ ...twoLaneFixture(), adapterSources: { mlx: adapterSource(["alpha"]) } }),
    /needs both SGA capability exports/,
  );
});

test("a declared, planned lane with no adapter arm is uncapturable, never pending capture", () => {
  // The sc-18212 defect, as a permanent mutation check in both directions: the SAME lane fixture
  // flips between "pending capture" and "uncapturable" purely on whether the adapter source carries
  // its arm — proving the categorization is derived from the dispatch, not from a hand list.
  const fixture = twoLaneFixture({
    extraLanes: [["candle:gamma", digest("d")]],
    plan: anchorPlan(
      planEntry("candle", "gamma"),
      planEntry("candle", "gamma", "candidate", "q8"),
    ),
  });
  const armed = buildStaleLaneReport(fixture);
  assert.deepEqual(armed.unmeasuredLanes.map((lane) => lane.lane), ["candle:gamma"]);
  assert.deepEqual(armed.capturability.uncapturableLanes, []);
  assert.deepEqual(armed.unmeasuredLanes[0].plan, { entries: 2, authoritative: 1 });

  const disarmed = buildStaleLaneReport({
    ...fixture,
    adapterSources: { mlx: adapterSource(["alpha"]), candle: adapterSource(["beta"]) },
  });
  assert.deepEqual(disarmed.unmeasuredLanes, [], "an armless lane may not print as pending capture");
  const gamma = disarmed.uncapturableLanes.find((lane) => lane.lane === "candle:gamma");
  assert.equal(gamma.status, "uncapturable");
  assert.equal(gamma.declared, true);
  assert.deepEqual(gamma.plan, { entries: 2, authoritative: 1 });
  assert.equal(disarmed.totals.unmeasuredLanes, 0);
  assert.equal(disarmed.totals.uncapturableLanes, 1);
});

test("a planned lane the closure table never declared joins the universe, with its arm status", () => {
  // sc-18104 §2d rows one and four: candle:qwen_image_edit (planned, undeclared, armless) and
  // candle:qwen_image (planned, undeclared, arm exists) were invisible to the report entirely.
  const report = buildStaleLaneReport(
    twoLaneFixture({
      plan: anchorPlan(
        planEntry("candle", "delta", "candidate"),
        planEntry("candle", "gamma", "candidate"),
      ),
    }),
  );
  assert.deepEqual(
    report.undeclaredLanes.map((lane) => [lane.lane, lane.capturable]),
    [["candle:delta", false], ["candle:gamma", true]],
  );
  assert.equal(report.totals.undeclaredLanes, 2);
  assert.deepEqual(report.capturability.uncapturableLanes, ["candle:delta"]);
  assert.ok(report.undeclaredLanes.every((lane) => lane.status === "undeclared"));
});

test("a non-eligible record neither counts as stale nor flips a lane out of pending capture", () => {
  // sc-18252: the currency population is `recordsNeedingDigest`'s — a fixture/candidate record
  // legitimately carries no closure digest. Counted naively it would (a) inflate the widened
  // evidence surface and (b) mark a never-captured lane as measured, hiding it from the
  // pending-capture list this report exists to keep honest.
  const report = buildStaleLaneReport(
    twoLaneFixture({
      extraLanes: [["candle:gamma", digest("d")]],
      extraRecords: [
        record({ id: "r-candidate", backend: "candle", provider: "gamma", modelId: "gamma_model", closureDigest: undefined, evidenceScope: "candidate" }),
        record({ id: "r-gated", backend: "candle", provider: "gamma", modelId: "gamma_model", closureDigest: undefined, status: "gated" }),
      ],
    }),
  );
  const gamma = report.unmeasuredLanes.find((lane) => lane.lane === "candle:gamma");
  assert.ok(gamma, "a lane with only non-eligible records is still pending capture");
  assert.deepEqual(gamma.records, { total: 0, stale: 0, current: 0, ineligible: 2 });
  assert.equal(gamma.impact.widenedEvidenceSurface, 0);
  assert.equal(report.totals.staleRecords, 3, "the non-eligible records added nothing stale");
});

test("the human report separates pending capture from uncapturable, and prints the derivation", () => {
  const fixture = twoLaneFixture({
    extraModels: [
      // An armless lane with a shipped binding but no corpus record: the binding proves current
      // admission state, not that a retired adapter arm captured anything.
      { id: "theta_model", candle: { calibrations: [binding("theta", OLD)] } },
    ],
    extraLanes: [
      ["candle:gamma", digest("d")],
      ["candle:delta", digest("e")],
      ["candle:theta", digest("f")],
    ],
    plan: anchorPlan(
      planEntry("candle", "gamma"),
      planEntry("candle", "delta"),
      planEntry("candle", "epsilon", "candidate"),
      // Undeclared AND armless: the report must name both missing prerequisites, not imply that
      // adding an adapter arm alone would make the lane measurable.
      planEntry("candle", "zeta", "candidate"),
    ),
    // No "beta" arm: the stale candle:beta lane doubles as the measured-but-armless case, so the
    // ranked table's CAPTURE column shows both values at once.
    adapterSources: { mlx: adapterSource(["alpha"]), candle: adapterSource(["gamma", "epsilon"]) },
  });
  const text = formatReport(buildStaleLaneReport(fixture));
  assert.match(
    text,
    /9 shipped calibration bindings are serving under a widened margin; 3 eligible evidence records are stale corpus debt, not runtime inputs\./,
  );
  assert.match(text, /PENDING CAPTURE \(declared, adapter arm exists, no measurement yet\): candle:gamma \(1 plan entries, 1 authoritative\)/);
  assert.match(text, /DECLARED\/PLANNED BUT UNCAPTURABLE/);
  assert.match(
    text,
    /candle:theta\s+declared=yes\s+plan=0 entries \(0 authoritative\)\s+bindings=1 shipped\s+records=0 eligible\s+status=stale/,
  );
  assert.match(
    text,
    /candle:delta\s+declared=yes\s+plan=1 entries \(1 authoritative\)\s+bindings=0 shipped\s+records=0 eligible\s+status=uncapturable/,
  );
  assert.match(
    text,
    /candle:zeta\s+declared=NO\s+plan=1 entries \(0 authoritative\)\s+bindings=0 shipped\s+records=0 eligible\s+status=undeclared/,
  );
  assert.match(
    text,
    /planned-but-undeclared lane needs both an adapter arm and a closure declaration/,
  );
  assert.doesNotMatch(text, /captured by a retired arm|evidence=.*bindings/);
  assert.match(text, /PLANNED BUT NEVER DECLARED/);
  assert.match(text, /candle:epsilon\s+plan=1 entries \(0 authoritative\)/);
  assert.match(text, /CAPTURE/);
  assert.match(text, /NO ARM/, "an armless stale lane is flagged in the ranked table");
  assert.ok(text.includes(CAPTURABILITY_SOURCE));
});

// sc-22738 (feature-end round 1). The strict-control OVERLAY partition.
//
// `config/inference-provider-closures.json` declares four lanes whose provider is a ControlNet
// overlay of a base catalog entry — `candle:krea_2_turbo_control`, `candle:z_image_control`,
// `mlx:krea_2_turbo_control`, `mlx:z_image_turbo_control`. None of them is a manifest model, so none
// can ever be an epic 22723 E1 `<modelId>:<tier>:<backend>` cell and `measure-memory-catalog.mjs
// --list` correctly never asks about them. Three of the four have no adapter arm, and the report
// used to grade those "uncapturable" — telling the reader adapter work was outstanding for a lane
// that is out of scope by construction. The declarations must STAY: production control renders load
// under these provider ids and their route currency is graded per (backend, provider).
test("strict-control overlay providers are reported as out of scope, not as uncapturable", async () => {
  const sources = await loadSources();
  const report = buildStaleLaneReport(sources);
  const catalogIds = new Set(sources.manifest.models.map((model) => model.id));

  // The partition is derived from the production allow-list, not from a list kept here.
  assert.deepEqual(
    report.capturability.overlayProviders,
    [
      ...shippedControlOverlayProviders(
        sources.controlWeightsSource,
        sources.manifest,
        SOURCE_PATHS.controlWeights,
      ),
    ],
  );
  assert.ok(
    report.capturability.overlayProviders.length > 0,
    "the control allow-list still names at least one non-catalog overlay engine",
  );
  for (const provider of report.capturability.overlayProviders) {
    assert.ok(!catalogIds.has(provider), `${provider} is a catalog model, not an overlay provider`);
  }
  // `sdxl` is an engine_id in the SAME table and IS a catalog model; it must never be partitioned
  // out, or a real tiered lane could leave the uncapturable grading through this door.
  assert.ok(catalogIds.has("sdxl"));
  assert.ok(!report.capturability.overlayProviders.includes("sdxl"));

  // Every declared closure lane whose provider is an overlay lands under the overlay heading, and
  // none of them is graded uncapturable.
  const declaredOverlay = [...sources.liveDigests.keys()]
    .filter((lane) =>
      report.capturability.overlayProviders.includes(lane.split(":").slice(1).join(":")),
    )
    .sort();
  assert.ok(declaredOverlay.length > 0, "the closure table still declares an overlay-provider lane");
  assert.deepEqual(report.capturability.overlayProviderLanes.slice().sort(), declaredOverlay);

  // …and the partition is the RIGHT one, judged from three sources the report does not consult
  // together: a declared closure lane is outside the E1 cell universe exactly when its provider is
  // neither a manifest model (so `--list` can key no `<modelId>:<tier>:<backend>` cell on it) nor
  // any `PROVIDER_FAMILIES` engine provider (so no anchor can name it). Without this the case would
  // only check the derivation against itself: dropping `z_image_control` from
  // `SHIPPED_CONTROL_WEIGHTS` would move `candle:z_image_control` back under "uncapturable" and
  // every self-referential assertion above would still hold.
  const familyProviders = new Set(
    Object.entries(PROVIDER_FAMILIES).map(([key, family]) => family.provider ?? key),
  );
  assert.deepEqual(
    declaredOverlay,
    [...sources.liveDigests.keys()]
      .filter((lane) => {
        const provider = lane.split(":").slice(1).join(":");
        return !catalogIds.has(provider) && !familyProviders.has(provider);
      })
      .sort(),
    "the overlay partition must be exactly the declared lanes no E1 cell can ever key on",
  );
  for (const lane of declaredOverlay) {
    assert.ok(
      !report.capturability.uncapturableLanes.includes(lane),
      `${lane} is an overlay provider and must not be graded uncapturable`,
    );
  }
  assert.equal(report.totals.overlayProviderLanes, report.overlayProviderLanes.length);

  const text = formatReport(report);
  assert.match(
    text,
    /STRICT-CONTROL OVERLAY PROVIDERS — OUT OF THE E1 CELL UNIVERSE, not uncapturable/,
  );
  assert.ok(text.includes(OVERLAY_PROVIDER_SOURCE));
  for (const lane of declaredOverlay) assert.ok(text.includes(lane), `${lane} is printed`);
});

// The derivation fails CLOSED: it may never quietly yield an empty partition, which would put the
// overlay lanes back under "uncapturable" without anything saying so.
test("the overlay-provider derivation refuses a table it cannot read", () => {
  const manifest = { models: [{ id: "sdxl" }] };
  assert.throws(
    () => shippedControlOverlayProviders("// the table moved", manifest, "x.rs"),
    /SHIPPED_CONTROL_WEIGHTS is no longer a parseable table/,
  );
  assert.throws(
    () =>
      shippedControlOverlayProviders(
        "pub const SHIPPED_CONTROL_WEIGHTS: &[ShippedControlWeight] = &[\n];",
        manifest,
        "x.rs",
      ),
    /names no engine_id at all/,
  );
  assert.throws(
    () => buildStaleLaneReport({ ...twoLaneFixture(), controlWeightsSource: undefined }),
    /SHIPPED_CONTROL_WEIGHTS is no longer a parseable table/,
  );
});

// sc-23001: YuE2 is declared in the closure table (its profile records carry the same currency
// term) but has no five-rung contract, so no adapter arm serves it. Its own harness captures it, and
// the report must say so instead of filing it as adapter work. The partition is read from the
// profile plan: without the plan the lane falls back to "uncapturable" (mutation: drop the
// `!harnesses.has` filter and the first assertion reds).
test("a lane a dedicated profile harness captures is reported under its harness, not as uncapturable", async () => {
  const sources = await loadSources();
  const report = buildStaleLaneReport(sources);
  const lanes = report.uncapturableLanes.map((lane) => lane.lane);
  assert.ok(!lanes.includes("candle:yue2"), `candle:yue2 is not adapter work: ${lanes}`);
  assert.deepEqual(report.capturability.profileHarnessLanes, ["candle:yue2"]);
  assert.equal(report.profileHarnessLanes[0].harness, "scripts/yue2-memory-profile.mjs");
  assert.equal(report.capturability.profileHarnessSource, PROFILE_HARNESS_SOURCE);
  assert.equal(report.totals.profileHarnessLanes, 1);
  assert.match(formatReport(report), /CAPTURED BY A DEDICATED PROFILE HARNESS[\s\S]*candle:yue2/);
  const without = buildStaleLaneReport({ ...sources, profileHarnessPlans: [] });
  assert.ok(without.uncapturableLanes.some((lane) => lane.lane === "candle:yue2"));
  assert.throws(
    () => buildStaleLaneReport({ ...sources, profileHarnessPlans: [{ lane: "candle:yue2" }] }),
    /must name its `lane` and `harness`/,
  );
});
