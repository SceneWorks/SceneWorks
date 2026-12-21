import { rustFacadeSource, rustFacadeFunction } from "./lib/rust-facade-source.mjs";
import assert from "node:assert/strict";
import { mkdir, mkdtemp, readFile, writeFile } from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import test, { before } from "node:test";
import { fileURLToPath } from "node:url";

import { stripJsoncComments } from "./lib/jsonc.mjs";
import { projectBuiltinMemoryEvidence, readBuiltinMemoryEvidence } from "./lib/builtin-memory-evidence.mjs";
import { declaredSyntheticOwnedAccounting } from "./lib/flux3-owned-accounting-fixture.mjs";
import { isCanonicalAnchorOverlay, loadMemoryCatalog } from "./lib/memory-catalog.mjs";
import {
  ANALYTIC_BASES,
  CONTRACT_LADDER_BACKENDS,
  MANIFEST_PATH,
  stagedResidencyExemptLanes,
  MEMORY_ANCHOR_SCHEMA_VERSION,
  PACKAGED_SOURCES_PATH,
  STORE_PATH,
  anchorCandidate,
  isCurrentAtPin,
  isIncumbent,
  observedOperatingEnvelope,
  assertEveryDerivableCorpusIsPackaged,
  assertPackagedSources,
  buildAnchorStore,
  carryManifestTierEvidence,
  catalogCells,
  contractEstimateEvidence,
  cellKey,
  envelopeEvidence,
  identityKey,
  implementedMeasuresByLane,
  implementedMeasuresForCandidate,
  classifyAnchorRole,
  inferencePin,
  isDerivable,
  inferenceProviderConstants,
  loadCorpora,
  LTX25_VARIANT_COMPONENTS,
  LTX25_WEIGHTS_INVENTORY_PATH,
  ltx25ComponentDeltas,
  phaseAllocatorEnvelopes,
  underivedReasonFor,
  loaderClosureDigestFor,
  locateInferenceCheckout,
  manifestTierEvidence,
  manifestSequentialRow,
  isReceiptPricedRoute,
  retainExceededBounds,
  RECEIPT_PRICED_ROUTES,
  packagedAnchorSources,
  providerByteConstants,
  selectRepresentative,
  serialiseStore,
} from "./extract-memory-anchors.mjs";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");

test("only the exact Ideogram 4.6 Dev Candle still cell keeps its resident anchor", () => {
  const candidate = {
    backend: "candle", modelId: "ideogram_4_6_dev", provider: "ideogram_4_6_dev",
    route: "ideogram_4_6_dev", geometry: { frames: 1 }, overlay: null,
    measuredRegime: {
      staged: false, decodeTiled: false, transformerWindowed: false, attentionChunked: false,
    },
  };
  assert.equal(isDerivable(candidate), true);
  assert.equal(isDerivable({ ...candidate, modelId: "ideogram_4" }), false);
  assert.equal(isDerivable({ ...candidate, route: "ideogram_4" }), false);
  assert.equal(isDerivable({ ...candidate, measuredRegime: undefined }), false);
  assert.equal(isDerivable({ ...candidate, overlay: "lora" }), false);
});

async function effectiveManifest() {
  return projectBuiltinMemoryEvidence(
    JSON.parse(stripJsoncComments(await readFile(path.join(ROOT, MANIFEST_PATH), "utf8"))),
    await readBuiltinMemoryEvidence(ROOT),
  );
}

// `loadMemoryCatalog` resolves the whole typed catalog; resolve it once and share it. Every build below uses
// the DEFAULT resolution — the same one `main()` and `npm run check:memory-anchors` use — so these
// assertions cover the shipped code path and are a property of the repo rather than of this host.
let matrix;
let store;
let cells;

before(async () => {
  matrix = await loadMemoryCatalog();
  store = await buildAnchorStore({ matrix });
  cells = await catalogCells(matrix);
});

// ---------------------------------------------------------------------------------------------
// AC 1 — every routing-catalog cell resolves to an anchor or an explicit analytic-only entry, with
// zero unclassified cells. SHAPE only: this must never pin how many models or anchors exist, or it
// becomes a frozen-corpus gate that a catalog addition fails for the wrong reason.
// ---------------------------------------------------------------------------------------------

test("sampled accounting extracts as typed observation, never a legacy peak anchor", () => {
  // Explicit synthetic CPU protocol object, not a retained physical measurement.
  const record = declaredSyntheticOwnedAccounting({ id: "cpu-protocol-only", status: "complete", evidenceScope: "authoritative", target: { modelId: "flux3_klein_base" }, strategy: { rung: "resident", engagedRungs: [], parameters: {} } });
  const corpus = { path: "cpu-fixture-only", sha256: "e".repeat(64) };
  const observation = observedOperatingEnvelope(record, corpus);
  assert.deepEqual(observation.recipe, record.observedExecutionRecipe);
  assert.deepEqual(observation.accounting, record.ownedProcessMemory);
  assert.deepEqual(observation.operatingConditions, record.observedOperatingConditions);
  assert.deepEqual(observation.source, { ...corpus, recordId: record.id });
  assert.equal(anchorCandidate(record, corpus), null);
  assert.equal(observation.accounting.unavailableMetrics.physicalResidentBytes, null);
  assert.equal(observation.operatingConditions.fitAuthorization, false);
  assert.equal("phaseActivePeakBytes" in observation, false);
  assert.equal("overallAllocatorEnvelopeBytes" in observation, false);
  const candidate = structuredClone(record); candidate.evidenceScope = "candidate";
  assert.equal(observedOperatingEnvelope(candidate, corpus), null);
  for (const mutate of [
    value => { value.observedMemory = { overall: { activeBytes: 100, allocatorBytes: 100, reclaimableBytes: 0 } }; },
    value => { value.strategy.engagedRungs.push("staged_residency"); },
    value => { value.observedExecutionRecipe.actualLoadSpecSha256 = "f".repeat(64); },
    value => { value.ownedProcessMemory.phases.denoise.samples = 1; },
    value => { value.ownedProcessMemory.identity.pid = 0; },
    value => { value.ownedProcessMemory.physicalNodes.push(0); },
    value => { value.ownedProcessMemory.unavailableMetrics.allocatorBytes = 120; },
    value => { value.observedOperatingConditions.fitAuthorization = true; },
    value => { value.observedOperatingConditions.gpuUuid = "GPU-00000000-0000-0000-0000-000000000001"; },
  ]) {
    const mutant = structuredClone(record); mutate(mutant);
    assert.throws(() => observedOperatingEnvelope(mutant, corpus));
  }
  // Aliased legacy-looking fields still cannot satisfy a legacy anchor.
  const aliased = structuredClone(record);
  aliased.observedMemory = { overall: { allocatorBytes: 120 } };
  aliased.diagnostics = { measurements: ["conditioning", "denoise", "decode"].map(phase => ({ name: `${phase}DevicePeakDelta`, value: 100 })) };
  assert.equal(anchorCandidate(aliased, corpus), null);
  assert.throws(() => observedOperatingEnvelope(aliased, corpus));
});

test("every catalog model x tier x lane is classified, with nothing unclassified", () => {
  const anchored = new Set(
    store.anchors.map((anchor) =>
      cellKey(anchor.modelId, anchor.backend, anchor.tier),
    ),
  );
  const analytic = new Set(
    store.analyticOnly.map((entry) =>
      cellKey(entry.modelId, entry.backend, entry.tier),
    ),
  );
  const catalog = new Set(
    cells.map((cell) => cellKey(cell.modelId, cell.backend, cell.tier)),
  );

  const unclassified = [...catalog].filter(
    (cell) => !anchored.has(cell) && !analytic.has(cell),
  );
  assert.deepEqual(
    unclassified,
    [],
    "every catalog cell must carry a classification",
  );

  const both = [...catalog].filter(
    (cell) => anchored.has(cell) && analytic.has(cell),
  );
  assert.deepEqual(both, [], "a cell is classified exactly once, never twice");

  const foreign = [...anchored, ...analytic].filter(
    (cell) => !catalog.has(cell),
  );
  assert.deepEqual(
    foreign,
    [],
    "the store must not carry a row the routing catalog cannot reach",
  );
});

test("the classification is shaped like the catalog, not like one corpus", () => {
  // SHAPE ONLY. Population counts ("anchors exist", "more than one model is anchored") were
  // removed under sc-22512/E8: they red when a measurement is retired or a corpus shrinks, which
  // is never a defect. What survives grades data that IS present — the lane spelling, and each
  // row's basis/reason/evidence agreement.
  assert.equal(store.schemaVersion, MEMORY_ANCHOR_SCHEMA_VERSION);
  const lanes = new Set([
    ...store.anchors.map((anchor) => anchor.backend),
    ...store.analyticOnly.map((entry) => entry.backend),
  ]);
  // SUBSET, not an exact roster: `deepEqual(["candle","mlx"])` is a population gate wearing a
  // shape gate's clothes — it reds when a lane's rows are all retired, which is absence. What is
  // actually enforceable at any population size is that no row spells a lane the loader cannot
  // route.
  for (const lane of lanes) {
    assert.ok(["candle", "mlx"].includes(lane), `unknown backend lane ${lane}`);
  }
  for (const entry of store.analyticOnly) {
    assert.ok(
      ANALYTIC_BASES.includes(entry.basis),
      `${entry.id}: unknown basis ${entry.basis}`,
    );
    assert.ok(
      entry.reason.trim().length > 0,
      `${entry.id}: a classification must state why`,
    );
    assert.equal(
      entry.evidence === null,
      entry.basis === "no_retained_evidence",
      `${entry.id}: the basis and the cited evidence must agree`,
    );
  }
  for (const anchor of store.anchors) {
    for (const phase of ["conditioning", "denoise", "decode"]) {
      assert.ok(
        Number.isInteger(anchor.phaseActivePeakBytes[phase]) &&
          anchor.phaseActivePeakBytes[phase] > 0,
        `${anchor.id}: an anchor carries a measured ${phase} peak`,
      );
    }
    assert.ok(
      anchor.source.path.length > 0 && anchor.source.sha256.length === 64,
    );
  }
});

// sc-22512 / E8: absence is an INPUT to the classification, never a failure. A model no corpus, no
// manifest tier table and no provider constant says anything about must still come out classified,
// with a stated reason — and the extractor must not throw on the way there. Built entirely in-test
// (nothing is committed) so this keeps asking its question no matter what the real corpus holds.
test("a catalog model with zero evidence of any kind is classified, not refused", async () => {
  const model = {
    id: "sc22512_unmeasured_model",
    backends: ["mlx"],
    axes: { mlx: { tiers: ["q4"] } },
    family: "sc22512-unmeasured-family",
    familyGroup: null,
    resolvedRoute: null,
    resolvedRoutes: { mlx: "sc22512_unmeasured_route" },
    modality: "image",
  };
  const built = await buildAnchorStore({ matrix: { models: [model] } });

  assert.deepEqual(built.anchors, [], "no retained render covers this cell, so it anchors nothing");
  assert.equal(built.analyticOnly.length, 1, "the cell is classified exactly once");
  const [row] = built.analyticOnly;
  assert.equal(row.modelId, model.id);
  assert.equal(row.backend, "mlx");
  assert.equal(row.tier, "q4");
  assert.equal(row.basis, "no_retained_evidence", "total absence is an explicit basis, not a gap");
  assert.equal(row.evidence, null, "a no-evidence row cites nothing");
  assert.ok(row.reason.trim().length > 0, "the classification states why it is analytic-only");
});

test("an unmeasured FLUX 3 Candle coordinate is advisory, never a fabricated anchor or bound", async () => {
  // Synthetic identity keeps this a missing-evidence test even after terminal real-weight evidence
  // is retained for the real flux3_klein route. No frozen zero-anchor population or currency gate.
  const model = {
    id: "sc26235_unmeasured_flux3_fixture",
    backends: ["candle"],
    axes: { candle: { tiers: ["default"] } },
    family: "flux3",
    familyGroup: 26233,
    resolvedRoute: null,
    resolvedRoutes: { candle: "sc26235_unmeasured_flux3_route" },
    modality: "image",
  };
  const built = await buildAnchorStore({ matrix: { models: [model] } });
  assert.deepEqual(built.anchors, []);
  assert.equal(built.analyticOnly.length, 1);
  const [entry] = built.analyticOnly;
  assert.equal(entry.modelId, model.id);
  assert.equal(entry.backend, "candle");
  assert.equal(entry.basis, "no_retained_evidence");
  assert.equal(entry.evidence, null);
  assert.ok(Object.values(entry).every((value) => typeof value !== "number"), "absence cannot invent a numeric bound");
  assert.ok(!Object.keys(entry).some((key) => /bytes|peak|currency|current/i.test(key)), "an advisory coordinate carries no admission/currentness claim");
});

test("the checked-in store is what the extractor produces", async () => {
  const committed = await readFile(path.join(ROOT, STORE_PATH), "utf8");
  assert.equal(
    serialiseStore(store),
    committed,
    `${STORE_PATH} is stale — re-run scripts/extract-memory-anchors.mjs`,
  );
});

test("an anchor's currency key is carried forward, never re-derived at the pin", async () => {
  const committed = JSON.parse(await readFile(path.join(ROOT, STORE_PATH), "utf8"));
  assert.ok(store.anchors.length > 0);
  for (const anchor of store.anchors) {
    const recorded = committed.anchors.find((entry) => entry.id === anchor.id);
    assert.ok(recorded, `${anchor.id}: must already exist in the committed store`);
    assert.equal(anchor.source.loaderClosureDigest, recorded.source.loaderClosureDigest);
  }
  // Controlled historical key: the extractor must preserve it even if every packaged
  // anchor happens to be current. Never require a particular live currency population.
  const fixture = structuredClone(committed);
  fixture.anchors[0].source.loaderClosureDigest = "a".repeat(64);
  assert.equal(loaderClosureDigestFor(fixture, fixture.anchors[0].id), "a".repeat(64));
  // A new anchor with nothing to carry forward fails LOUDLY rather than borrowing the pin's digest.
  assert.throws(
    () => loaderClosureDigestFor(committed, "brand:new:anchor:id"),
    /has no recorded loader-closure digest/,
  );
});

// ---------------------------------------------------------------------------------------------
// AC 2 — extraction is deterministic.
// ---------------------------------------------------------------------------------------------

test("re-running over the same corpora reproduces the store byte-identically", async () => {
  const first = serialiseStore(await buildAnchorStore({ matrix }));
  const second = serialiseStore(await buildAnchorStore({ matrix }));
  assert.equal(first, second);
});

test("the store is a pure function of the committed evidence, not of iteration order", async () => {
  // The previous output is not an input: there is no carry-forward, so `--check` (which rebuilds
  // and compares) asks exactly the question a regeneration answers, and no row can survive on the
  // strength of having been written once.
  // A hand-inserted row — the shape `--check` used to seed itself with — does not survive a
  // rebuild, whether it cites a walked corpus or one this run never sees.
  // A cell the rebuild will NOT re-derive an anchor for. Preferably a real unanchored catalog cell;
  // if coverage is ever total, a coordinate outside the catalog serves the same purpose — either
  // way the hand-written row must not survive. Asserting that an unanchored cell EXISTS would be an
  // inverted absence gate: it reds the day coverage becomes complete (sc-22512/E8).
  const unanchored =
    cells.find(
      (cell) =>
        !store.anchors.some(
          (anchor) =>
            cellKey(anchor.modelId, anchor.backend, anchor.tier) ===
            cellKey(cell.modelId, cell.backend, cell.tier),
        ),
    ) ?? { modelId: "sc22512_no_such_model", backend: "mlx", tier: "q4" };
  // Likewise absence-tolerant: with an empty anchor set there is no row to copy the shape from, and
  // an empty template still exercises the question ("does a written row survive a rebuild?").
  const template = store.anchors[0] ?? { source: {} };
  const handWritten = (id, source) => ({
    ...template,
    id,
    modelId: unanchored.modelId,
    backend: unanchored.backend,
    tier: unanchored.tier,
    transformerVariant: null,
    decoder: null,
    source: { ...template.source, ...source },
  });
  const seeded = await buildAnchorStore({
    matrix,
    existingStore: {
      schemaVersion: 1,
      anchors: [
        // One citing a corpus this run walks, one citing evidence it never sees: neither is
        // re-derivable from the committed tree, so neither may reach the store.
        handWritten("hand:inserted", {}),
        handWritten("hand:outside-the-corpora", {
          path: "docs/proving/sc-22509-candle.json",
        }),
      ],
      analyticOnly: [],
    },
  });
  assert.deepEqual(
    seeded.anchors.filter((anchor) => anchor.id.startsWith("hand:")),
    [],
    "no row survives a rebuild on the strength of having been written once",
  );
  assert.equal(serialiseStore(seeded), serialiseStore(store));

  const explicitlyOff = await buildAnchorStore({ matrix, inferenceRoot: null });
  assert.equal(
    serialiseStore(store),
    serialiseStore(explicitlyOff),
    "the default resolution reads no inference checkout, so the output is host-independent",
  );
  const ids = store.anchors.map((anchor) => anchor.id);
  assert.deepEqual(
    ids,
    [...ids].sort(),
    "anchors are emitted in a stable sorted order",
  );
  const analyticIds = store.analyticOnly.map((entry) => entry.id);
  assert.deepEqual(
    analyticIds,
    [...analyticIds].sort(),
    "analytic rows are emitted sorted",
  );
});

// ---------------------------------------------------------------------------------------------
// The anchor store and the Rust loader's compiled-in evidence list are two halves of one contract.
// Nothing else cross-checks them: `validate_anchor` hard-rejects an anchor whose `source.path` is
// absent from `PACKAGED_MEMORY_ANCHOR_SOURCES`, so a store citing anything else is unloadable.
// This is also how a concurrent story's anchors (sc-22509) reach the store: its corpus lands under
// a walked root AND in that list, and the regeneration derives its rows again.
// ---------------------------------------------------------------------------------------------

test("every anchor cites a corpus compiled into PACKAGED_MEMORY_ANCHOR_SOURCES", async () => {
  const packaged = packagedAnchorSources(
    await readFile(path.join(ROOT, PACKAGED_SOURCES_PATH), "utf8"),
  );
  assert.ok(packaged.size > 0, "the compiled-in evidence list must parse");
  const foreign = store.anchors
    .filter((anchor) => !packaged.has(anchor.source.path))
    .map((anchor) => `${anchor.id} -> ${anchor.source.path}`);
  assert.deepEqual(
    foreign,
    [],
    `every anchor's source must be compiled in via ${PACKAGED_SOURCES_PATH}, or the Rust loader ` +
      "rejects the store as citing a file that is not retained evidence",
  );
});

test("an anchor citing evidence outside the compiled-in list is refused, not emitted", () => {
  const packaged = new Set(["docs/generated/memory-calibration-evidence.json"]);
  assert.doesNotThrow(() =>
    assertPackagedSources(
      [
        {
          id: "ok",
          source: { path: "docs/generated/memory-calibration-evidence.json" },
        },
      ],
      packaged,
    ),
  );
  assert.throws(
    () =>
      assertPackagedSources(
        [
          {
            id: "foreign:concurrent-story",
            source: { path: "docs/proving/sc-22509-candle.json" },
          },
        ],
        packaged,
      ),
    /docs\/proving\/sc-22509-candle\.json/,
    "a row whose corpus is not compiled in would not load, so it must not be written",
  );
});

test("the compiled-in evidence list is parsed from its declaration, not guessed", () => {
  const source = [
    "const PACKAGED_MEMORY_ANCHOR_SOURCES: &[(&str, &str)] = &[",
    '    ("docs/calibration/one.json", include_str!("../../../docs/calibration/one.json")),',
    '    ("docs/generated/two.json", include_str!("../../../docs/generated/two.json")),',
    "];",
    "",
    'const OTHER: &str = include_str!("../../../docs/generated/three.json");',
  ].join("\n");
  assert.deepEqual(
    [...packagedAnchorSources(source)].sort(),
    ["docs/calibration/one.json", "docs/generated/two.json"],
    "an include_str! outside the list is not part of the anchors' source domain",
  );
  assert.throws(
    () => packagedAnchorSources("const SOMETHING_ELSE: u32 = 1;"),
    /no longer declares PACKAGED_MEMORY_ANCHOR_SOURCES/,
  );
});

test("an overlay render does not anchor an ordinary base cell", () => {
  // krea's q4 MLX evidence is control-branch-only, under its own `*_control` provider: it measures
  // a different resident set, so it may bound the cell but never anchor it.
  for (const anchor of store.anchors) {
    // The dedicated identity routes' baseline workload is the actual reference-conditioned
    // render. It has its own model quant and must carry positive measured identity residency.
    if (anchor.overlay === "identity") {
      assert.ok(isCanonicalAnchorOverlay(anchor), `${anchor.id}: invalid dedicated identity evidence`);
      continue;
    }
    assert.equal(
      anchor.overlay,
      null,
      `${anchor.id}: an overlay render must not anchor a cell`,
    );
  }
  // SHAPE, not census: if the overlay-only evidence ever leaves the corpus there is nothing to
  // assert about, and failing here would red a measurement's retirement rather than a defect.
  const overlayEvidenced = store.analyticOnly.filter(
    (entry) => entry.evidence?.values?.overlay,
  );
  for (const entry of overlayEvidenced) {
    assert.equal(entry.basis, "measured_envelope");
    assert.match(
      entry.reason,
      /overlay/,
      `${entry.id}: the row must say why it is not anchored`,
    );
  }
});

test("a clean render outranks an overlay render of the same cell, whatever its envelope", () => {
  // The rule anchors already follow, applied to the weaker evidence too: an overlay envelope is a
  // measurement of a DIFFERENT resident set, so it may only speak for a cell nothing clean covers.
  const cell = { modelId: "example", backend: "mlx", tier: "q4" };
  const render = (id, allocatorBytes, overlay) => ({
    id,
    backend: "mlx",
    observedMemory: { overall: { allocatorBytes } },
    target: { modelId: "example", tier: "q4", provider: "example", overlay },
  });
  const corpora = [
    {
      path: "docs/generated/example.json",
      sha256: "a".repeat(64),
      records: [
        render("overlay", 900, "control:1"),
        render("clean", 100, "none"),
      ],
    },
  ];
  const chosen = envelopeEvidence(corpora, cell);
  assert.equal(
    chosen.recordId,
    "clean",
    "the smaller CLEAN envelope wins over a larger overlay",
  );
  assert.equal(
    chosen.values.overlay,
    undefined,
    "a clean row cites no overlay",
  );

  const overlayOnly = envelopeEvidence(
    [{ ...corpora[0], records: [render("overlay", 900, "control:1")] }],
    cell,
  );
  assert.equal(
    overlayOnly.recordId,
    "overlay",
    "overlay evidence is still cited when it is all",
  );
  assert.equal(overlayOnly.values.overlay, "control:1");
});

// ---------------------------------------------------------------------------------------------
// The extraction rules themselves.
// ---------------------------------------------------------------------------------------------

const corpus = { path: "docs/generated/example.json", sha256: "a".repeat(64) };

const record = (overrides = {}) => ({
  id: "imc-example",
  backend: "mlx",
  loadShape: "eager_materialization",
  calibrationFingerprint: "example-v1",
  observedMemory: { overall: { allocatorBytes: 10 } },
  strategy: { engagedRungs: ["resident"] },
  target: {
    modelId: "example",
    tier: "q4",
    mode: "text_to_image",
    provider: "example",
    geometry: { width: 1024, height: 1024, frames: 1 },
  },
  diagnostics: {
    measurements: [
      { name: "conditioningActivePeak", value: 1 },
      { name: "denoiseActivePeak", value: 2 },
      { name: "decodeActivePeak", value: 3 },
    ],
  },
  ...overrides,
});

// ---------------------------------------------------------------------------------------------
// Measured lower bounds are retired by re-measurement, and only by re-measurement (sc-22738).
// ---------------------------------------------------------------------------------------------

/** One retained `exceededBounds` entry: the bernini bf16 stop, at `capturedAt`, on `hostBytes`. */
const stop = (id, capturedAt, overrides = {}) => ({
  entry: {
    id,
    backend: "mlx",
    loadShape: "eager_materialization",
    calibrationFingerprint: "bernini-v1",
    capturedAt,
    referenceCount: 0,
    observedFootprintBytes: 97_147_294_328,
    ceilingBytes: 94_822_600_832,
    hardware: { memoryBytes: 137_438_953_472 },
    reason: "physical_footprint_at_or_above_94822600832:observed_97147294328",
    target: {
      modelId: "bernini",
      tier: "bf16",
      mode: "text_to_video",
      provider: "bernini",
      overlay: "none",
      geometry: { width: 848, height: 480, frames: 49 },
    },
    ...overrides,
  },
  corpus: { path: `docs/calibration/sc-1/${id}.json`, sha256: "a".repeat(64) },
  cell: { modelId: "bernini", modelFamily: "bernini" },
});

/** A COMPLETED render of the same cell, as `anchorCandidate` reports it. */
const completion = (capturedAt, overrides = {}) =>
  anchorCandidate(
    record({
      id: `imc-${capturedAt}`,
      capturedAt,
      hardware: { memoryBytes: 137_438_953_472 },
      target: {
        modelId: "bernini",
        tier: "bf16",
        mode: "text_to_video",
        provider: "bernini",
        geometry: { width: 848, height: 480, frames: 49 },
      },
      ...overrides,
    }),
    corpus,
  );

test("a later completed render of the cell retires the bound; an earlier one does not", () => {
  const bound = stop("exc-1", "2026-09-06T10:00:00.000Z");
  assert.deepEqual(retainExceededBounds([bound], []), [bound], "no completion, the bound stands");
  assert.deepEqual(
    retainExceededBounds([bound], [completion("2026-09-07T10:00:00.000Z")]),
    [],
    "a completion AFTER the stop proves the cell completes: the bound is retired",
  );
  assert.deepEqual(
    retainExceededBounds([bound], [completion("2026-09-05T10:00:00.000Z")]),
    [bound],
    "a completion BEFORE the stop is what the stop superseded, not the other way round",
  );
  // The candidate carries the two terms the rule needs, read from the record.
  const later = completion("2026-09-07T10:00:00.000Z");
  assert.equal(later.capturedAt, "2026-09-07T10:00:00.000Z");
  assert.equal(later.hostMemoryBytes, 137_438_953_472);
});

test("a completion supersedes only on a host no larger, at covering geometry, of the same identity", () => {
  const bound = stop("exc-1", "2026-09-06T10:00:00.000Z");
  const later = "2026-09-07T10:00:00.000Z";
  for (const [label, candidate] of [
    ["a 512 GiB host says nothing about the 128 GiB host that was stopped",
      completion(later, { hardware: { memoryBytes: 549_755_813_888 } })],
    ["a shorter clip is below the bound's geometry",
      completion(later, { target: { modelId: "bernini", tier: "bf16", mode: "text_to_video", provider: "bernini", geometry: { width: 848, height: 480, frames: 25 } } })],
    ["another tier of the same model",
      completion(later, { target: { modelId: "bernini", tier: "q4", mode: "text_to_video", provider: "bernini", geometry: { width: 848, height: 480, frames: 49 } } })],
    ["another mode of the same model",
      completion(later, { target: { modelId: "bernini", tier: "bf16", mode: "text_to_image", provider: "bernini", geometry: { width: 848, height: 480, frames: 49 } } })],
    ["an overlay render does not answer for the base cell",
      completion(later, { target: { modelId: "bernini", tier: "bf16", mode: "text_to_video", provider: "bernini", overlay: "control:1", geometry: { width: 848, height: 480, frames: 49 } } })],
    ["a record with no timestamp cannot be ordered and supersedes nothing",
      completion(later, { capturedAt: undefined })],
    ["a record with no host size cannot be graded against the stopped host",
      completion(later, { hardware: {} })],
  ]) {
    assert.deepEqual(retainExceededBounds([bound], [candidate]), [bound], label);
  }
  // A smaller host and a larger geometry both still supersede: the inequality only gets stronger.
  assert.deepEqual(
    retainExceededBounds([bound], [
      completion(later, { hardware: { memoryBytes: 68_719_476_736 }, target: { modelId: "bernini", tier: "bf16", mode: "text_to_video", provider: "bernini", geometry: { width: 1280, height: 720, frames: 81 } } }),
    ]),
    [],
  );
  // An overlay BOUND is retired by an overlay completion of the same overlay, and only that.
  const overlayBound = stop("exc-o", "2026-09-06T10:00:00.000Z", {
    target: { modelId: "bernini", tier: "bf16", mode: "text_to_video", provider: "bernini", overlay: "control:1", geometry: { width: 848, height: 480, frames: 49 } },
  });
  assert.deepEqual(retainExceededBounds([overlayBound], [completion(later)]), [overlayBound]);
  assert.deepEqual(
    retainExceededBounds([overlayBound], [
      completion(later, { target: { modelId: "bernini", tier: "bf16", mode: "text_to_video", provider: "bernini", overlay: "control:1", geometry: { width: 848, height: 480, frames: 49 } } }),
    ]),
    [],
  );
});

test("a later stop at the same geometry replaces the earlier one; other geometries all stay", () => {
  const earlier = stop("exc-1", "2026-09-06T10:00:00.000Z", { observedFootprintBytes: 99_000_000_000 });
  const later = stop("exc-2", "2026-09-07T10:00:00.000Z", { observedFootprintBytes: 95_000_000_000 });
  assert.deepEqual(
    retainExceededBounds([earlier, later], []),
    [later],
    "the later measurement stands even though the earlier footprint was larger: it was taken under a loader the later run re-measured",
  );
  assert.deepEqual(retainExceededBounds([later, earlier], []), [later], "order-independent");
  const wider = stop("exc-3", "2026-09-05T10:00:00.000Z", {
    target: { modelId: "bernini", tier: "bf16", mode: "text_to_video", provider: "bernini", overlay: "none", geometry: { width: 1280, height: 720, frames: 81 } },
  });
  assert.deepEqual(
    retainExceededBounds([earlier, later, wider], []),
    [later, wider],
    "a stop at another geometry is another inequality and stays",
  );
  const undated = stop("exc-4", undefined);
  assert.deepEqual(
    retainExceededBounds([undated, later], []),
    [undated, later],
    "an entry with no timestamp is neither replaced nor a replacement",
  );
  // A completion after the later stop retires it, and the earlier one is already gone.
  assert.deepEqual(retainExceededBounds([earlier, later], [completion("2026-09-08T10:00:00.000Z")]), []);
});

test("a record missing any phase peak cannot anchor", () => {
  assert.ok(anchorCandidate(record(), corpus) !== null);
  const partial = record();
  partial.diagnostics.measurements.pop();
  assert.equal(anchorCandidate(partial, corpus), null);
  assert.equal(
    anchorCandidate(record({ observedMemory: { overall: {} } }), corpus),
    null,
    "an envelope-free record cannot anchor",
  );
});

test("dedicated identity anchors require actual reference and identity residency evidence", () => {
  const identity = record();
  identity.status = "runtime_complete";
  Object.assign(identity.target, { modelId: "pulid_flux_dev", provider: "pulid_flux",
    mode: "character_image", overlay: "identity", referenceCount: 1 });
  identity.quality = { result: "passed" };
  identity.loadability = { result: "passed" };
  identity.scenarios = [{ name: "overlay", result: "passed" }];
  identity.diagnostics.execution = "executed";
  identity.diagnostics.measurements.push(
    { name: "nativeIdentityExecuted", unit: "count", value: 1 },
    { name: "referenceImages", unit: "count", value: 1 },
    { name: "identityResidentBytes", unit: "bytes", value: 12345 },
  );
  const candidate = anchorCandidate(identity, corpus);
  assert.equal(candidate.overlay, "identity");
  assert.equal(candidate.referenceCount, 1);
  assert.equal(candidate.identityResidentBytes, 12345);
  const gated = structuredClone(identity);
  gated.status = "gated";
  assert.equal(anchorCandidate(gated, corpus), null);
  const unobserved = structuredClone(identity);
  unobserved.diagnostics.measurements.pop();
  assert.equal(anchorCandidate(unobserved, corpus), null);
  const wrongModel = structuredClone(identity);
  wrongModel.target.modelId = "flux_dev";
  assert.equal(anchorCandidate(wrongModel, corpus), null);
});

test("the representative is the largest envelope, tie-broken by path then record id", () => {
  const make = (id, envelope, sourcePath) => ({
    overallAllocatorEnvelopeBytes: envelope,
    recordId: id,
    sourcePath,
  });
  assert.equal(
    selectRepresentative([make("b", 1, "a.json"), make("a", 2, "z.json")])
      .recordId,
    "a",
  );
  assert.equal(
    selectRepresentative([make("b", 2, "z.json"), make("a", 2, "a.json")])
      .recordId,
    "a",
  );
  assert.equal(
    selectRepresentative([make("b", 2, "a.json"), make("a", 2, "a.json")])
      .recordId,
    "a",
  );
  // Total: the same candidates in any order select the same record.
  const candidates = [
    make("b", 2, "a.json"),
    make("a", 2, "a.json"),
    make("c", 1, "a.json"),
  ];
  assert.equal(
    selectRepresentative([...candidates].reverse()).recordId,
    selectRepresentative(candidates).recordId,
  );
});

// SW-6138: a render measured under the loader the pin ships outranks a larger one measured under a
// loader that has since moved. The fused kernels LOWERED krea_2_turbo, z_image_turbo and
// flux2_klein_9b, and envelope-first kept the stale, larger record forever.
test("a LOWER render current at the pin outranks a HIGHER stale one; with none current, size decides as before", () => {
  const make = (id, envelope, current) => ({
    overallAllocatorEnvelopeBytes: envelope,
    recordId: id,
    sourcePath: `${id}.json`,
    current,
  });
  const stale = make("stale", 53_280_000_000, false);
  const fresh = make("fresh", 48_070_000_000, true);
  assert.equal(selectRepresentative([stale, fresh]).recordId, "fresh");
  assert.equal(selectRepresentative([fresh, stale]).recordId, "fresh");
  // Among current renders the largest still wins.
  assert.equal(selectRepresentative([fresh, make("fresh-big", 49e9, true)]).recordId, "fresh-big");
  // No current render: the unchanged rule, the largest stale one represents the cell.
  assert.equal(selectRepresentative([stale, make("older", 40e9, false)]).recordId, "stale");
  assert.equal(selectRepresentative([make("legacy", 60e9, undefined), make("older", 40e9, false)]).recordId, "legacy");
  // Derivability still comes first: a current render the law cannot price never wins.
  const still = (staged) => ({ backend: "candle", modelId: "krea_2_turbo", transformerVariant: null, decoder: null, geometry: { frames: 1 },
    measuredRegime: { staged, decodeTiled: false, attentionChunked: false, transformerWindowed: false } });
  const underivable = { ...make("fresh-raw", 30e9, true), ...still(false) };
  const derivable = { ...make("stale-staged", 50e9, false), ...still(true) };
  assert.equal(selectRepresentative([underivable, derivable]).recordId, "stale-staged");
});

test("with no render current at the pin, the render the store already anchors keeps its cell", () => {
  // SW-7285: a pin bump that moves the lane's loader closure turns the render that won BY
  // currency stale again. Size must not then hand the cell back to an older, larger render: that
  // would be a runtime change made by staleness alone (sc-22738), and the older render — never
  // anchored — carries no currency key to extract with.
  const make = (id, envelope, current, incumbent) => ({
    overallAllocatorEnvelopeBytes: envelope,
    recordId: id,
    sourcePath: `${id}.json`,
    current,
    incumbent,
  });
  const incumbent = make("recaptured", 48_070_000_000, false, true);
  const older = make("older-larger", 53_280_000_000, false, false);
  assert.equal(selectRepresentative([older, incumbent]).recordId, "recaptured");
  assert.equal(selectRepresentative([incumbent, older]).recordId, "recaptured");
  // A render current at the pin still replaces the incumbent, whatever its size.
  const fresh = make("fresh", 40e9, true, false);
  assert.equal(selectRepresentative([incumbent, fresh, older]).recordId, "fresh");
  // With no incumbent the unchanged rule: the largest stale render represents the cell.
  assert.equal(selectRepresentative([make("a", 40e9, false, false), make("b", 41e9, false, false)]).recordId, "b");
  // Between two CURRENT renders the incumbent preference does not apply: the largest envelope
  // wins, so a fresh capture measuring more corrects an underestimated anchor (PR #3542 review).
  const currentIncumbent = make("current-incumbent", 40e9, true, true);
  const largerCurrent = make("larger-current", 50e9, true, false);
  assert.equal(selectRepresentative([currentIncumbent, largerCurrent]).recordId, "larger-current");
  assert.equal(selectRepresentative([largerCurrent, currentIncumbent]).recordId, "larger-current");
  // ...and a smaller current capture does not displace a larger current incumbent.
  const smallerCurrent = make("smaller-current", 30e9, true, false);
  assert.equal(selectRepresentative([smallerCurrent, currentIncumbent]).recordId, "current-incumbent");
  // The incumbent is read from the store's anchor ids, regime anchors included.
  const candidate = {
    modelId: "krea_2_turbo", backend: "candle", tier: "bf16", transformerVariant: null, decoder: null,
    regime: null, calibrationFingerprint: "fp", recordId: "imc-1",
  };
  const id = "krea_2_turbo:candle:bf16:base:base:fp:imc-1";
  assert.equal(isIncumbent(candidate, { anchors: [{ id }] }), true);
  assert.equal(isIncumbent(candidate, { anchors: [], regimeAnchors: [{ id }] }), true);
  assert.equal(isIncumbent(candidate, { anchors: [{ id: `${id}0` }] }), false);
  assert.equal(isIncumbent(candidate, null), false);
});

test("currency at the pin: captured AT the declared revision, or carrying the declared digest", () => {
  const closures = { inferenceRevision: "a".repeat(40), models: { "krea_2_turbo:candle": { digest: "d".repeat(64) } } };
  const candidate = (overrides) => ({
    modelId: "krea_2_turbo", backend: "candle", tier: "bf16", transformerVariant: null, decoder: null,
    regime: null, calibrationFingerprint: "fp", recordId: "imc-1", inferenceRevision: "b".repeat(40), ...overrides,
  });
  const store = (digest) => ({ anchors: [{ id: "krea_2_turbo:candle:bf16:base:base:fp:imc-1", source: { loaderClosureDigest: digest } }] });
  // A freshly ingested record at the pin has no stamped key yet and is current by construction.
  assert.equal(isCurrentAtPin(candidate({ inferenceRevision: "a".repeat(40) }), { closures, previousStore: { anchors: [] } }), true);
  // An older record is current exactly when its carried key equals the declaration.
  assert.equal(isCurrentAtPin(candidate({}), { closures, previousStore: store("d".repeat(64)) }), true);
  assert.equal(isCurrentAtPin(candidate({}), { closures, previousStore: store("e".repeat(64)) }), false);
  assert.equal(isCurrentAtPin(candidate({}), { closures, previousStore: { anchors: [] } }), false);
  // A lane with no declaration is never current.
  assert.equal(isCurrentAtPin(candidate({ modelId: "unknown", inferenceRevision: "a".repeat(40) }), { closures, previousStore: null }), false);
});

test("an MLX window opened above its resident set outranks a cold-request render of the same cell", () => {
  // sc-22667 (epic 22657 D3). The retained z_image_turbo q4 MLX corpus shape: the cold-request
  // record's overall envelope (19.14 GB) is within allocator jitter of a warm re-capture's, so
  // envelope-first would pick between them by chance — and the cold record's conditioning level
  // (2.27 GB) sits below the 5.83 GB resident set the core law subtracts, so it derives nothing.
  const mlx = (id, envelope, measurements) => ({
    backend: "mlx",
    overallAllocatorEnvelopeBytes: envelope,
    recordId: id,
    sourcePath: "docs/generated/memory-calibration-evidence.json",
    ...measurements,
  });
  const cold = mlx("cold", 19_138_127_416, { residentSetSeen: false });
  const warm = mlx("warm", 18_900_000_000, { residentSetSeen: true });
  assert.equal(selectRepresentative([cold, warm]).recordId, "warm");
  assert.equal(selectRepresentative([warm, cold]).recordId, "warm");
  // Between two records of the same kind the envelope still decides; a record predating the flag
  // (no field at all) ranks with the cold ones.
  const legacy = mlx("legacy", 19_200_000_000, {});
  assert.equal(selectRepresentative([legacy, cold]).recordId, "legacy");
  assert.equal(selectRepresentative([legacy, warm]).recordId, "warm");
  // …and the flag is read off the record's own diagnostics, only on the MLX lane.
  const record = (backend, value) => ({
    id: `r-${backend}`,
    backend,
    target: {
      modelId: "z_image_turbo",
      provider: "z_image_turbo",
      tier: "q4",
      geometry: { width: 768, height: 768, frames: 1 },
    },
    loadShape: "eager_materialization",
    strategy: { engagedRungs: ["resident"] },
    observedMemory: { overall: { allocatorBytes: 1 } },
    diagnostics: {
      measurements: [
        ...(backend === "mlx"
          ? [
              { name: "conditioningActivePeak", unit: "bytes", value: 1 },
              { name: "denoiseActivePeak", unit: "bytes", value: 1 },
              { name: "decodeActivePeak", unit: "bytes", value: 1 },
            ]
          : [
              { name: "conditioningDevicePeakDelta", unit: "bytes", value: 1 },
              { name: "denoiseDevicePeakDelta", unit: "bytes", value: 1 },
              { name: "decodeDevicePeakDelta", unit: "bytes", value: 1 },
            ]),
        ...(value === null
          ? []
          : [{ name: "residentSetMaterializedBeforeWindow", unit: "count", value }]),
      ],
    },
  });
  const corpus = { path: "docs/generated/example.json", sha256: "0".repeat(64) };
  assert.equal(anchorCandidate(record("mlx", 1), corpus).residentSetSeen, true);
  assert.equal(anchorCandidate(record("mlx", 0), corpus).residentSetSeen, false);
  assert.equal(anchorCandidate(record("mlx", null), corpus).residentSetSeen, false);
  assert.equal(anchorCandidate(record("candle", 1), corpus).residentSetSeen, false);
});

test("derivability outranks envelope, so a cell is never anchored by a render its law refuses", () => {
  const candle = (id, envelope, regime) => ({
    backend: "candle",
    transformerVariant: null,
    decoder: null,
    geometry: { width: 1024, height: 1024, frames: 1, fps: null },
    measuredRegime: {
      decodeTiled: false,
      transformerWindowed: false,
      staged: false,
      attentionChunked: false,
      ...regime,
    },
    overallAllocatorEnvelopeBytes: envelope,
    recordId: id,
    sourcePath: "docs/generated/example.json",
  });
  // The shape of the retained Krea corpus: the LARGEST envelope is the resident-only capture, which
  // is the one composition `derive_image_phase_peaks` refuses. Envelope-first would anchor the cell
  // from a row rejected on every lookup.
  const resident = candle("resident", 25_171_066_880, {});
  const staged = candle("staged", 22_352_494_592, { staged: true });
  assert.equal(
    isDerivable(resident),
    false,
    "a resident candle composition is not derivable",
  );
  assert.equal(isDerivable(staged), true, "the shallow staged composition is");
  assert.equal(selectRepresentative([resident, staged]).recordId, "staged");
  assert.equal(selectRepresentative([staged, resident]).recordId, "staged");

  // Every deeper rung is refused too: the anchor must be the SHALLOWEST optimized composition.
  for (const deeper of [
    "decodeTiled",
    "attentionChunked",
    "transformerWindowed",
  ]) {
    assert.equal(
      isDerivable(candle("deeper", 1, { staged: true, [deeper]: true })),
      false,
      `${deeper} is deeper than the law prices`,
    );
  }
  // The MLX video law rejects no composition outright — its regime guards are anchor-vs-request —
  // so this rule must not silently withdraw MLX rows.
  assert.equal(isDerivable({ backend: "mlx", measuredRegime: {} }), true);
});

test("a candle lane whose engine has no staged composition is anchored by its resident render", async () => {
  // sc-22734. `staged_residency` is a STRUCTURAL exemption for SenseNova on both lanes: one fused
  // dual-path checkpoint with no separable conditioning component, so no staged render exists to
  // anchor from and the resident one is the only composition the cell can ever be captured in.
  // Before this the extractor discarded those captures and the cells fell to analytic-only, which
  // would have spent a real GPU campaign producing renders nothing could use.
  const manifest = {
    models: [
      {
        id: "sensenova_u1_8b_infographic_v3",
        candle: {
          memoryStrategyStructuralExemptions: {
            staged_residency: { overlays: ["none"], evidence: [] },
          },
        },
        mlx: {
          memoryStrategyStructuralExemptions: {
            staged_residency: { overlays: ["none"], evidence: [] },
          },
        },
      },
      { id: "qwen_image", candle: {} },
    ],
  };
  const lanes = stagedResidencyExemptLanes(manifest);
  assert.deepEqual(
    [...lanes].sort(),
    ["sensenova_u1_8b_infographic_v3:candle", "sensenova_u1_8b_infographic_v3:mlx"],
    "the exempt lanes are derived from the manifest, never hand-kept",
  );

  const candle = (modelId, regime) => ({
    modelId,
    backend: "candle",
    transformerVariant: null,
    decoder: null,
    geometry: { width: 1024, height: 1024, frames: 1, fps: null },
    measuredRegime: {
      decodeTiled: false,
      transformerWindowed: false,
      staged: false,
      attentionChunked: false,
      ...regime,
    },
    overallAllocatorEnvelopeBytes: 1,
    recordId: modelId,
    sourcePath: "docs/generated/example.json",
  });

  // The exempt cell: resident derives, and the staged shape it can never actually be measured in
  // is refused rather than silently preferred.
  assert.equal(isDerivable(candle("sensenova_u1_8b_infographic_v3", {}), lanes), true);
  assert.equal(
    isDerivable(candle("sensenova_u1_8b_infographic_v3", { staged: true }), lanes),
    false,
    "a staged anchor on a cell that declares staging impossible is not a record the law can price",
  );
  // Deeper rungs stay refused on the exempt lane too.
  for (const deeper of ["decodeTiled", "attentionChunked", "transformerWindowed"]) {
    assert.equal(
      isDerivable(candle("sensenova_u1_8b_infographic_v3", { [deeper]: true }), lanes),
      false,
      `${deeper} is deeper than the law prices, exemption or not`,
    );
  }
  // And NOTHING moves for an ordinary cell — the exemption is per (model, lane), not a mode.
  assert.equal(isDerivable(candle("qwen_image", {}), lanes), false);
  assert.equal(isDerivable(candle("qwen_image", { staged: true }), lanes), true);
  // The default argument is what every existing caller and every packaged row still takes.
  assert.equal(isDerivable(candle("sensenova_u1_8b_infographic_v3", {})), false);
  assert.equal(isDerivable(candle("sensenova_u1_8b_infographic_v3", { staged: true })), true);

  // Representative selection follows the same rule, so an exempt cell's resident capture wins.
  assert.equal(
    selectRepresentative(
      [candle("sensenova_u1_8b_infographic_v3", { staged: true }), candle("sensenova_u1_8b_infographic_v3", {})],
      lanes,
    ).measuredRegime.staged,
    false,
  );

  // The real manifest declares the exemption for both shipped SenseNova ids (Infographic V3 and its
  // distilled twin; SW-F408 retired U1 8B and Infographic V2) on both lanes.
  const realManifest = await effectiveManifest();
  const realLanes = stagedResidencyExemptLanes(realManifest);
  for (const modelId of realManifest.models
    .filter((model) => model.id.startsWith("sensenova_u1_8b"))
    .map((model) => model.id)) {
    for (const backend of ["mlx", "candle"]) {
      assert.ok(
        realLanes.has(`${modelId}:${backend}`),
        `${modelId}:${backend} must carry the structural exemption the arm relies on`,
      );
    }
  }
  // sc-22738: the exemption is no longer hypothetical. When sc-22734 landed it, no packaged anchor
  // sat on an exempt lane, and this asserted that "before" state — which the wave-3 MLX campaign
  // was built to end: it captured all eighteen SenseNova MLX cells, every one in the resident
  // composition the exemption exists to admit. So the snapshot is replaced by the invariant it was
  // standing in for, which holds on both sides of that campaign.
  const store = await buildAnchorStore({ matrix });
  const onExemptLane = store.anchors.filter((anchor) => realLanes.has(`${anchor.modelId}:${anchor.backend}`));
  for (const anchor of store.anchors) {
    if (realLanes.has(`${anchor.modelId}:${anchor.backend}`)) {
      // The only composition such a cell can be captured in, and the flag that says so.
      assert.equal(anchor.measuredRegime.staged, false, `${anchor.id}: an exempt lane anchors resident`);
      assert.equal(
        anchor.stagedResidencyStructurallyNotApplicable,
        true,
        `${anchor.id}: an exempt lane's packaged row states the exemption`,
      );
      continue;
    }
    assert.equal(
      anchor.stagedResidencyStructurallyNotApplicable,
      undefined,
      `${anchor.id}: the field is emitted only when true, so every other packaged row is byte-identical`,
    );
  }
  // Both campaigns captured all three tiers on each SenseNova lane. SW-F408 retired the U1 8B and
  // Infographic V2 catalog ids, whose anchors left the store with them.
  assert.deepEqual(
    [...new Set(onExemptLane.map((anchor) => `${anchor.modelId}:${anchor.backend}`))].sort(),
    [
      "sensenova_u1_8b_infographic_v3",
      "sensenova_u1_8b_infographic_v3_fast",
    ].flatMap((modelId) => ["candle", "mlx"].map((backend) => `${modelId}:${backend}`)).sort(),
    "both campaigns' SenseNova lanes are the exempt lanes the store carries",
  );
  assert.equal(onExemptLane.length, 12, "three tiers on each of those four lanes");
});

// The staged-residency inversion in isDerivable applies to every structurally exempt Candle
// lane. This test covers the retained Anima and Iris lanes alongside the SenseNova-only test.
test("the staged-residency inversion governs every exempt candle lane, not only the SenseNova family", async () => {
  const realManifest = await effectiveManifest();
  const lanes = stagedResidencyExemptLanes(realManifest);

  // The expected set is DERIVED from the manifest — no frozen count, no hand-kept list — so a
  // model that gains or loses the declaration moves this with no second edit here.
  const expectedCandle = realManifest.models
    .filter(
      (model) => model.candle?.memoryStrategyStructuralExemptions?.staged_residency,
    )
    .map((model) => `${model.id}:candle`)
    .sort();
  assert.deepEqual(
    [...lanes].filter((lane) => lane.endsWith(":candle")).sort(),
    expectedCandle,
  );

  // These shipped non-SenseNova lanes pin the exemption coverage to actual providers.
  const NON_SENSENOVA_EXEMPT = [
    "anima_base",
    "anima_aesthetic",
    "anima_turbo",
    // sc-25690: the two Iris-3B task routes. Depth and restoration load no text encoder (one
    // backbone forward on the export's shipped empty-prompt states), so their candle contracts
    // classify staged residency structurally not applicable and their anchors invert the same way.
    "iris_3b_depth",
    "iris_3b_restore",
    // SW-F380: Kandinsky ImageSR 2.0 ships a baked zero-text checkpoint (no text encoder to stage),
    // so its candle contract classifies staged residency structurally not applicable.
    "kandinsky_imagesr_2",
  ];
  for (const modelId of NON_SENSENOVA_EXEMPT) {
    assert.ok(
      lanes.has(`${modelId}:candle`),
      `${modelId}:candle declares staged_residency structurally not applicable`,
    );
  }
  assert.deepEqual(
    expectedCandle.filter((lane) => !lane.startsWith("sensenova_u1_8b")).sort(),
    NON_SENSENOVA_EXEMPT.map((modelId) => `${modelId}:candle`).sort(),
    "the exempt candle lanes outside the SenseNova family are exactly the ones named above",
  );

  const candidate = (modelId, regime) => ({
    modelId,
    backend: "candle",
    transformerVariant: null,
    decoder: null,
    geometry: { width: 1024, height: 1024, frames: 1, fps: null },
    measuredRegime: {
      decodeTiled: false,
      transformerWindowed: false,
      staged: false,
      attentionChunked: false,
      ...regime,
    },
    overallAllocatorEnvelopeBytes: 1,
    recordId: modelId,
    sourcePath: "docs/generated/example.json",
  });

  // For each exempt lane, a resident render is the admissible anchor, and a staged
  // corpus on a lane that declares staging structurally impossible is refused rather than
  // preferred — which is the same claim the SenseNova case makes, on lanes it never drove.
  for (const modelId of NON_SENSENOVA_EXEMPT) {
    assert.equal(
      isDerivable(candidate(modelId, {}), lanes),
      true,
      `${modelId}: the resident render is the exempt lane's admissible anchor`,
    );
    assert.equal(
      isDerivable(candidate(modelId, { staged: true }), lanes),
      false,
      `${modelId}: a staged corpus on a structurally-exempt lane is not a record the law can price`,
    );
  }
});

/**
 * sc-22736. The candle branch of `isDerivable` mirrors `derive_image_phase_peaks`, which is a STILL
 * law: it demands `frames == 1` and a pipeline-axis-free record. A candle VIDEO cell is priced by
 * the video law instead — `video_admission.rs::anchor_derived_phase_peaks` maps the request's own
 * lane onto `AnchorBackend` and calls `derive_video_phase_peaks_for_cell` for BOTH lanes, and
 * `MemoryAnchor::derive_video_phase_peaks` carries no backend gate — so applying the still law to a
 * video row refuses records the law would happily price, and leaves the cell unanchored.
 *
 * Mutations this kills:
 * - deleting the `frames > 1` branch (every candle video row becomes underivable again);
 * - widening it to `frames >= 1` (a still would stop being held to the shallow-staged rule);
 * - reading `frames` without the still-defaulting `?? 1` (an axis-free record would flip lanes).
 */
test("a candle VIDEO record is derivable under the video law, not the still image law", () => {
  const candleVideo = (frames, regime = {}, axes = {}) => ({
    backend: "candle",
    // The LTX-2.5 candle rows the plan has declared since sc-22725 state both pipeline axes; the
    // Wan and SCAIL-2 rows sc-22736 adds state neither (`axisFree` below). Both must be derivable.
    transformerVariant: "distilled",
    decoder: "conv",
    ...axes,
    geometry: { width: 768, height: 512, frames, fps: 24 },
    measuredRegime: {
      decodeTiled: false,
      transformerWindowed: false,
      staged: true,
      attentionChunked: false,
      ...regime,
    },
    overallAllocatorEnvelopeBytes: 1,
    recordId: `candle-video-f${frames}`,
    sourcePath: "docs/generated/example.json",
  });
  const axisFree = { transformerVariant: null, decoder: null };
  assert.equal(isDerivable(candleVideo(145)), true, "the shipped LTX-2.5 candle geometry");
  assert.equal(isDerivable(candleVideo(81)), true, "an axis-keyed row at the Wan geometry");
  // The Wan 2.2 / SCAIL-2 candle rows: multi-frame and AXIS-FREE. Explicit, because the helper's
  // default axes would otherwise leave the axis-free shape unexercised (sc-22736 review).
  assert.equal(
    isDerivable(candleVideo(81, {}, axisFree)),
    true,
    "the Wan / SCAIL-2 candle geometry with no pipeline axes",
  );
  assert.equal(isDerivable(candleVideo(77, { staged: false }, axisFree)), true, "resident SCAIL-2");
  assert.equal(isDerivable(candleVideo(121, { decodeTiled: true }, axisFree)), true);
  // The video law's regime guards are all anchor-vs-request, so a bounded video capture is still a
  // usable row — exactly as it is on MLX.
  assert.equal(isDerivable(candleVideo(81, { decodeTiled: true })), true);
  assert.equal(isDerivable(candleVideo(81, { staged: false })), true);
  // A STILL keeps the image law, pipeline axes and all.
  assert.equal(isDerivable({ ...candleVideo(1) }), false, "a still with pipeline axes");
  // A record that states no frames axis at all is classified as the still it is, not promoted.
  assert.equal(
    isDerivable({ ...candleVideo(145), geometry: { width: 1024, height: 1024, fps: null } }),
    false,
    "an axis-free candle record stays under the still law",
  );
});

test("every emitted anchor cites a compiled-in corpus, and every retained corpus is compiled in", async () => {
  const manifest = await effectiveManifest();
  const exemptLanes = stagedResidencyExemptLanes(manifest);
  const store = await buildAnchorStore({ matrix });
  const packaged = packagedAnchorSources(
    await readFile(path.join(ROOT, PACKAGED_SOURCES_PATH), "utf8"),
  );
  for (const anchor of store.anchors) {
    assert.ok(
      packaged.has(anchor.source.path),
      `${anchor.id} cites an unpackaged corpus`,
    );
  }
  // THE CONVERSE (sc-22666, epic 22657 E5). Packaging used to be an opt-in a story could defer,
  // because the image lane priced cells with slopes fitted on Krea Turbo and anchoring another
  // model from a freshly committed corpus would have borrowed them. The law fits nothing since
  // sc-22663, so an unpackaged corpus that could anchor a catalog cell is now a defect: the
  // generator must fail rather than classify the cell analytic-only beside its own evidence.
  const corpora = await loadCorpora(ROOT);
  const catalogByCell = new Map(
    (await catalogCells(matrix)).map((cell) => [
      cellKey(cell.modelId, cell.backend, cell.tier),
      cell,
    ]),
  );
  assert.doesNotThrow(() =>
    assertEveryDerivableCorpusIsPackaged(corpora, packaged, catalogByCell, exemptLanes),
  );
  // SHAPE, not a census: whichever corpora are retained, dropping any ONE of them from the
  // packaged list must be caught, and the failure must name the file and the cells it strands.
  const anchoredPaths = [
    ...new Set(store.anchors.map((anchor) => anchor.source.path)),
  ].sort();
  assert.ok(anchoredPaths.length > 0, "the store must cite at least one corpus");
  for (const dropped of anchoredPaths) {
    const narrowed = new Set([...packaged].filter((item) => item !== dropped));
    assert.throws(
      () =>
        assertEveryDerivableCorpusIsPackaged(corpora, narrowed, catalogByCell, exemptLanes),
      (error) =>
        error.message.includes(dropped) &&
        /not compiled into PACKAGED_MEMORY_ANCHOR_SOURCES/.test(error.message),
      `dropping ${dropped} from the packaged list must fail the run`,
    );
  }
});

test("a newly packaged candle corpus anchors its own cells rather than bounding them", async () => {
  const store = await buildAnchorStore({ matrix });
  // sc-15859's three Z-Image-Turbo candle captures and sc-15817's qwen candle ladder were retained
  // but unpackaged before sc-22666. They are compiled in now, so they ANCHOR their cells, and
  // those cells must no longer appear on the analytic-only side (a cell is classified once).
  for (const [modelId, tiers] of [
    ["z_image_turbo", ["bf16", "q4", "q8"]],
    ["qwen_image", ["q4"]],
  ]) {
    for (const tier of tiers) {
      assert.ok(
        store.anchors.some(
          (anchor) =>
            anchor.modelId === modelId &&
            anchor.backend === "candle" &&
            anchor.tier === tier,
        ),
        `${modelId}:candle:${tier} must be anchored from its packaged corpus`,
      );
      assert.equal(
        store.analyticOnly.some(
          (row) =>
            row.modelId === modelId &&
            row.backend === "candle" &&
            row.tier === tier,
        ),
        false,
        `${modelId}:candle:${tier} is anchored, so it cannot also be analytic-only`,
      );
    }
  }
});

// ---------------------------------------------------------------------------------------------
// `contract_estimate` (sc-22666, epic 22657 E5): a cell whose backend block publishes a
// `memoryStrategyContract` is priced by the worker as a CONTRACT-ONLY per-rung ladder (sc-22664),
// not as one manifest scalar repeated, so classifying it `manifest_tier_declaration` would put its
// evidence in the wrong place.
// ---------------------------------------------------------------------------------------------

test("a published memoryStrategyContract outranks a bare manifest tier declaration", async () => {
  const store = await buildAnchorStore({ matrix });
  const manifest = await effectiveManifest();
  const publishesContract = (row) =>
    Boolean(
      manifest.models?.find((model) => model.id === row.modelId)?.[row.backend]
        ?.memoryStrategyContract,
    );
  // SHAPE: whichever cells fall through to a manifest-only basis, none of them may be one whose
  // contract is published, whose lane implements the ladder AND which carries the ladder's
  // inputs (sc-22667: the staged row, on a non-receipt-priced route) — that is the precedence
  // claim, stated without pinning a count. A published contract on a lane with no ladder, on a
  // receipt-priced route, or without the row is NOT misplaced on a manifest row; the worker never
  // rescales those (see the lane-restriction and ladder-input tests).
  const misplaced = store.analyticOnly
    .filter((row) => row.basis === "manifest_tier_declaration")
    .filter(
      (row) =>
        publishesContract(row) &&
        CONTRACT_LADDER_BACKENDS.includes(row.backend) &&
        !isReceiptPricedRoute(row.route) &&
        manifestSequentialRow(manifest, row) !== null,
    )
    .map((row) => row.id);
  assert.deepEqual(
    misplaced,
    [],
    "a ladder-lane cell whose contract is published is a contract_estimate, never a bare manifest row",
  );
  for (const row of store.analyticOnly.filter(
    (item) => item.basis === "contract_estimate",
  )) {
    assert.ok(publishesContract(row), `${row.id} cites a contract that is not published`);
    assert.match(row.reason, /per-rung ladder/);
    assert.ok(
      row.evidence?.path?.endsWith("/memoryStrategyContract"),
      `${row.id} must cite the contract block it was classified from`,
    );
    assert.ok(
      (row.evidence?.values?.declaredRungs ?? "").length > 0,
      `${row.id} must carry the rungs the contract declares`,
    );
    // The reason says the ladder rescales the MANIFEST ROW, so where the manifest declares that
    // row the evidence must carry it: a row cannot assert a rescale of figures it drops.
    const declared = manifestTierEvidence(manifest, MANIFEST_PATH, "sha", {
      modelId: row.modelId,
      backend: row.backend,
      tier: row.tier,
    });
    if (declared !== null) {
      for (const [key, value] of Object.entries(declared.values)) {
        assert.equal(
          row.evidence?.values?.[key],
          value,
          `${row.id} must carry the manifest ${key} its reason says the ladder rescales`,
        );
      }
    }
  }
  assert.ok(
    ANALYTIC_BASES.indexOf("contract_estimate") <
      ANALYTIC_BASES.indexOf("manifest_tier_declaration"),
    "the basis order IS the precedence",
  );
});

test("every contract_estimate row is on a lane that implements the per-rung ladder", async () => {
  // The `contract_estimate` reason asserts a specific worker mechanism: the manifest row rescaled
  // by the image law's per-rung ratios. That is `floor_pseudo_anchor` in the CANDLE strategy; the
  // mlx fit gate has no such path. Read the worker sources so the claim is checked against the
  // code that would have to change, not against a literal repeated in two places.
  const laneSources = {
    candle: "crates/sceneworks-worker/src/candle_memory_strategy.rs",
    mlx: "crates/sceneworks-worker/src/mlx_fit_gate.rs",
  };
  const implementing = [];
  for (const [backend, relative] of Object.entries(laneSources)) {
    const source = await rustFacadeSource(path.join(ROOT, relative));
    if (/fn floor_pseudo_anchor\b/.test(source)) implementing.push(backend);
  }
  assert.deepEqual(
    [...CONTRACT_LADDER_BACKENDS].sort(),
    implementing.sort(),
    "CONTRACT_LADDER_BACKENDS must name exactly the lanes whose source implements the ladder",
  );
  const store = await buildAnchorStore({ matrix });
  // SHAPE: no row on a lane without the mechanism, whatever the counts are.
  const offLane = store.analyticOnly
    .filter((row) => row.basis === "contract_estimate")
    .filter((row) => !implementing.includes(row.backend))
    .map((row) => `${row.id} (${row.backend})`);
  assert.deepEqual(
    offLane,
    [],
    "a contract_estimate row asserts a ladder its lane does not implement",
  );
});

// ---------------------------------------------------------------------------------------------
// sc-22667 (epic 22657 feature-end round, AT-4/E5): `contract_estimate` asserts a worker
// mechanism — `floor_anchor` in `candle_memory_strategy.rs` — that runs only when the manifest
// declares the raw staged row AND the route is not receipt-priced. The basis is keyed on exactly
// those two inputs, and the receipt-priced list is read back from the worker source.
// ---------------------------------------------------------------------------------------------

test("RECEIPT_PRICED_ROUTES mirrors the worker's is_receipt_priced, read from its source", async () => {
  const source = await rustFacadeSource(
    path.join(ROOT, "crates/sceneworks-worker/src/candle_memory_strategy.rs"),
  );
  const body = source.match(
    /pub\(crate\) fn is_receipt_priced\(engine_id: &str\) -> bool \{([\s\S]*?)\n\}/,
  );
  assert.ok(body, "the worker still names its receipt-priced families in is_receipt_priced");
  const routes = new Set();
  for (const [, literal] of body[1].matchAll(/engine_id == "([^"]+)"/g)) {
    routes.add(literal);
  }
  const helpers = [...body[1].matchAll(/\b(is_[a-z0-9_]+)\(engine_id\)/g)].map(
    ([, helper]) => helper,
  );
  assert.ok(helpers.length > 0, "is_receipt_priced delegates to per-family helpers");
  assert.equal(body[1].replace(/\b(is_[a-z0-9_]+)\(engine_id\)|engine_id\s*==\s*"[^"]+"|\|\|/g, "").trim(), "",
    "every receipt-priced expression must be understood");
  const { source: registry } = await rustFacadeFunction(
    path.join(ROOT, "crates/sceneworks-worker/src/memory_route_registry.rs"), "gate_family",
  );
  const gateBody = registry.match(
    /pub\(crate\) fn gate_family\(engine_id: &str\) -> Option<MemoryGateFamily> \{\s*use MemoryGateFamily::\*;\s*Some\(match engine_id \{([\s\S]*?)\n\s*\}\)\s*\}/,
  );
  assert.ok(gateBody, "the shared gate_family uses an engine-id match");
  const families = new Map();
  const arm = /((?:"[^"\n]+"\s*\|\s*)*"[^"\n]+")\s*=>\s*([A-Za-z0-9_]+)\s*,/g;
  for (const [, patterns, family] of gateBody[1].matchAll(arm)) {
    const ids = [...patterns.matchAll(/"([^"]+)"/g)].map(([, id]) => id);
    families.set(family, [...(families.get(family) ?? []), ...ids]);
  }
  const remainder = gateBody[1].replace(arm, "").replace(/_\s*=>\s*return None\s*,/, "").trim();
  assert.equal(remainder, "", "every gate_family arm must be understood");
  for (const helper of helpers) {
    const helperBody = source.match(
      new RegExp(`fn ${helper}\\(engine_id: &str\\) -> bool \\{([\\s\\S]*?)\\n\\}`),
    );
    assert.ok(helperBody, `${helper} is defined on the worker`);
    const family = helperBody[1].match(
      /^\s*crate::memory_route_registry::gate_family\(engine_id\)\s*==\s*Some\(crate::memory_route_registry::MemoryGateFamily::([A-Za-z0-9_]+)\)\s*$/,
    );
    assert.ok(family, `${helper} delegates to exactly one shared gate family`);
    const ids = families.get(family[1]);
    assert.ok(ids?.length, `${family[1]} has registered engine ids`);
    for (const id of ids) routes.add(id);
  }
  assert.deepEqual(
    [...RECEIPT_PRICED_ROUTES].sort(),
    [...routes].sort(),
    "the extractor's receipt-priced list must equal the worker's, in both directions",
  );
  assert.ok(routes.size >= 10, `the worker names ${routes.size} receipt-priced routes`);
});

test("contract_estimate is keyed on the ladder's inputs: a sequential row on a non-receipt-priced route", async () => {
  const store = await buildAnchorStore({ matrix });
  const manifest = await effectiveManifest();
  const publishesContract = (row) =>
    Boolean(
      manifest.models?.find((model) => model.id === row.modelId)?.[row.backend]
        ?.memoryStrategyContract,
    );
  const candle = store.analyticOnly.filter((row) =>
    CONTRACT_LADDER_BACKENDS.includes(row.backend),
  );
  const estimates = candle.filter((row) => row.basis === "contract_estimate");
  // Captures can replace the last contract-only row with measured evidence. Keep the
  // fallback's positive case covered independently of which cells have been measured.
  const contractCell = (await catalogCells(matrix)).find((row) =>
    publishesContract(row) && CONTRACT_LADDER_BACKENDS.includes(row.backend) &&
    !isReceiptPricedRoute(row.route) && manifestSequentialRow(manifest, row) !== null,
  );
  assert.ok(contractCell, "the catalog has an eligible contract-only fallback");
  const contractEvidence = contractEstimateEvidence(manifest, MANIFEST_PATH, "sha", contractCell);
  assert.ok(contractEvidence, "an unmeasured eligible cell has contract estimate evidence");
  assert.equal(
    contractEvidence.values.sequentialPeakGb,
    String(manifestSequentialRow(manifest, contractCell)),
  );
  // SHAPE: every contract_estimate row carries the row it rescales and sits on a route the
  // worker would actually rescale for.
  for (const row of estimates) {
    const declared = manifestSequentialRow(manifest, row);
    assert.notEqual(declared, null, `${row.id} has no sequentialPeakGb row to rescale`);
    assert.equal(
      row.evidence?.values?.sequentialPeakGb,
      String(declared),
      `${row.id} must carry the staged row the reason says the ladder rescales`,
    );
    assert.equal(
      isReceiptPricedRoute(row.route),
      false,
      `${row.id} is receipt-priced; its floor is a sealed receipt, never a rescaled row`,
    );
    assert.match(row.reason, /sequentialPeakGb/);
    assert.match(row.reason, /not receipt-priced/);
  }
  // …and the converse: no cell that HAS both inputs (and a published contract) fell through.
  const fellThrough = candle
    .filter((row) => row.basis !== "contract_estimate")
    .filter(
      (row) =>
        publishesContract(row) &&
        !isReceiptPricedRoute(row.route) &&
        manifestSequentialRow(manifest, row) !== null &&
        row.basis !== "measured_envelope",
    )
    .map((row) => `${row.id} (${row.basis})`);
  assert.deepEqual(fellThrough, [], "a cell with the ladder's inputs is a contract_estimate");
  // Row-less contracts still have manifest-only cells; receipt-priced cells may now be anchored.
  const excluded = candle.filter(
    (row) =>
      publishesContract(row) &&
      ["manifest_tier_declaration", "no_retained_evidence"].includes(row.basis),
  );
  // Captures can anchor every receipt-priced cell. Exercise this exclusion directly so
  // adding evidence cannot erase the negative case.
  const receiptCell = (await catalogCells(matrix)).find((row) =>
    publishesContract(row) && CONTRACT_LADDER_BACKENDS.includes(row.backend) &&
    isReceiptPricedRoute(row.route) && manifestSequentialRow(manifest, row) !== null,
  );
  assert.ok(receiptCell, "a receipt-priced contract with a staged row exists");
  assert.equal(contractEstimateEvidence(manifest, MANIFEST_PATH, "sha", receiptCell), null);
  assert.notEqual(
    contractEstimateEvidence(manifest, MANIFEST_PATH, "sha", { ...receiptCell, route: "lens" }),
    null,
    "the receipt-priced route is the input excluding this otherwise eligible contract",
  );
  assert.ok(
    excluded.some((row) => manifestSequentialRow(manifest, row) === null),
    "a published contract with no sequentialPeakGb row stays on a manifest basis",
  );
});

test("manifestSequentialRow reads the tier's own row, with the worker's nvfp4 -> q8 fallback", () => {
  const manifest = {
    models: [
      {
        id: "m",
        candle: { sequentialPeakGb: { q4: 5.5, q8: 7.25, bf16: "9" } },
      },
    ],
  };
  const cell = (tier) => ({ modelId: "m", backend: "candle", tier });
  assert.equal(manifestSequentialRow(manifest, cell("q4")), 5.5);
  assert.equal(manifestSequentialRow(manifest, cell("nvfp4")), 7.25);
  assert.equal(manifestSequentialRow(manifest, cell("bf16")), null, "a string is not a row");
  assert.equal(manifestSequentialRow(manifest, cell("int8")), null);
  assert.equal(
    manifestSequentialRow(manifest, { modelId: "m", backend: "mlx", tier: "q4" }),
    null,
  );
});

test("an axis-free record keys on a spelling no stated axis can produce", () => {
  const axisFree = anchorCandidate(record(), corpus);
  const stated = anchorCandidate(
    record({
      target: {
        ...record().target,
        transformerVariant: "dev",
        decoder: "conv",
      },
    }),
    corpus,
  );
  assert.notEqual(identityKey(axisFree), identityKey(stated));
  assert.ok(identityKey(axisFree).endsWith(":-:-"));
});

test("only measured manifest tier tables become evidence", () => {
  const manifest = {
    models: [
      {
        id: "example",
        candle: {
          measured: true,
          vramGbByTier: { q4: 18.4 },
          sequentialPeakGb: { q4: 5.7 },
        },
        mlx: { measured: false, vramGbByTier: { q4: 18.4 } },
      },
    ],
  };
  const cell = { modelId: "example", backend: "candle", tier: "q4" };
  const evidence = manifestTierEvidence(
    manifest,
    "manifest.jsonc",
    "b".repeat(64),
    cell,
  );
  assert.deepEqual(evidence.values, {
    vramGbByTier: "18.4",
    sequentialPeakGb: "5.7",
  });
  assert.equal(
    manifestTierEvidence(manifest, "manifest.jsonc", "b".repeat(64), {
      ...cell,
      backend: "mlx",
    }),
    null,
    "an unmeasured declaration is not evidence",
  );
  assert.equal(
    manifestTierEvidence(manifest, "manifest.jsonc", "b".repeat(64), {
      ...cell,
      tier: "bf16",
    }),
    null,
    "a tier the table does not declare is not evidence",
  );
});

test("manifest tier provenance survives unrelated manifest drift but not a measured-value change", () => {
  const cell = { modelId: "example", backend: "candle", tier: "q4" };
  const previousEvidence = {
    repo: null,
    revision: null,
    path: "manifest.jsonc#example/candle",
    sha256: "a".repeat(64),
    recordId: null,
    envelopeBytes: null,
    values: { vramGbByTier: "18.4", sequentialPeakGb: "5.7" },
  };
  const previousStore = {
    analyticOnly: [
      {
        id: "analytic:example:candle:q4",
        basis: "manifest_tier_declaration",
        evidence: previousEvidence,
      },
    ],
  };
  const unchangedContract = { ...previousEvidence, sha256: "b".repeat(64) };
  assert.equal(
    carryManifestTierEvidence(previousStore, cell, unchangedContract).sha256,
    previousEvidence.sha256,
  );

  const changedContract = {
    ...unchangedContract,
    values: { ...unchangedContract.values, vramGbByTier: "19.1" },
  };
  assert.equal(
    carryManifestTierEvidence(previousStore, cell, changedContract).sha256,
    changedContract.sha256,
  );
});

test("only top-level provider constants are read as provider facts", () => {
  const source = [
    "pub const TEXT_ENCODER_BYTES: u64 = 66_714_912_872;",
    "pub const NOT_BYTES: u64 = 5;",
    "    const FIXTURE_BYTES: u64 = 1_000;",
    "fn helper() { const INNER_BYTES: u64 = 7; }",
  ].join("\n");
  assert.deepEqual(providerByteConstants(source), {
    TEXT_ENCODER_BYTES: "66714912872",
    NOT_BYTES: "5",
  });
});

test("a catalog cell that cannot name its family or route fails by name, not by serde", async () => {
  // Both fields are non-optional on the Rust side; `JSON.stringify` DROPS an undefined value, so an
  // unguarded miss would ship a store whose only symptom is a "missing field" from the loader.
  const model = {
    id: "example",
    backends: ["mlx"],
    axes: { mlx: { tiers: ["q4"] } },
    family: "example-family",
    familyGroup: null,
    resolvedRoute: null,
    resolvedRoutes: { mlx: "example_route" },
    modality: "image",
  };
  assert.deepEqual(
    (await catalogCells({ models: [model] })).map((cell) => [
      cell.modelFamily,
      cell.route,
    ]),
    [["example-family", "example_route"]],
  );
  await assert.rejects(
    () => catalogCells({ models: [{ ...model, family: null }] }),
    /example \(mlx\): the routing catalog publishes null for family\/familyGroup/,
  );
  await assert.rejects(
    () => catalogCells({ models: [{ ...model, resolvedRoutes: {} }] }),
    /example \(mlx\): the routing catalog publishes null for resolvedRoutes\.mlx\/resolvedRoute/,
  );
});

const writeProviderCrate = async (root, crate, body) => {
  const dir = path.join(root, "crates/media/mlx-gen", crate, "src");
  await mkdir(dir, { recursive: true });
  await writeFile(path.join(dir, "memory_strategy.rs"), body);
};

test("provider constants are read from the longest-prefix crate, at the cited revision", async () => {
  // Drives the checkout limb against a directory SHAPED like the pinned inference tree, so the
  // opt-in path is exercised without a real cargo checkout of it.
  const checkout = await mkdtemp(path.join(os.tmpdir(), "anchor-inference-"));
  await writeProviderCrate(
    checkout,
    "mlx-gen-flux",
    "pub const FLUX_BYTES: u64 = 1;\n",
  );
  await writeProviderCrate(
    checkout,
    "mlx-gen-flux2",
    "pub const FLUX2_BYTES: u64 = 2_000;\n",
  );
  await writeProviderCrate(
    checkout,
    "mlx-gen-z",
    "pub const SHORT_PREFIX_BYTES: u64 = 4;\n",
  );
  await writeProviderCrate(
    checkout,
    "mlx-gen-z-image",
    "pub const Z_BYTES: u64 = 3;\n",
  );
  await writeProviderCrate(checkout, "mlx-gen-empty", "pub fn nothing() {}\n");
  const revision = "d".repeat(40);
  const constants = await inferenceProviderConstants(
    checkout,
    revision,
    new Set(["flux2_dev", "z_image_turbo", "empty", "unmatched_model"]),
  );

  assert.deepEqual([...constants.keys()].sort(), [
    "flux2_dev",
    "z_image_turbo",
  ]);
  const flux2 = constants.get("flux2_dev");
  assert.deepEqual(
    flux2.values,
    { FLUX2_BYTES: "2000" },
    "`flux2_dev` matches mlx-gen-flux2, not the shorter mlx-gen-flux prefix",
  );
  assert.equal(flux2.repo, "SceneWorks/inference");
  assert.equal(
    flux2.revision,
    revision,
    "a foreign citation names the revision it was read at",
  );
  assert.equal(
    flux2.path,
    "crates/media/mlx-gen/mlx-gen-flux2/src/memory_strategy.rs",
  );
  assert.match(flux2.sha256, /^[0-9a-f]{64}$/);
  assert.deepEqual(
    constants.get("z_image_turbo").values,
    { Z_BYTES: "3" },
    "`z_image_turbo` matches mlx-gen-z-image, though mlx-gen-z is also a legal prefix of it",
  );
  assert.equal(
    constants.get("empty"),
    undefined,
    "a crate with no constants contributes nothing",
  );

  assert.equal(
    (await inferenceProviderConstants(null, revision, new Set(["flux2_dev"])))
      .size,
    0,
    "with no checkout the limb reads nothing at all — the default for every generation",
  );
});

test("the pinned checkout is located by the pin's own short hash, or not at all", async () => {
  const home = await mkdtemp(path.join(os.tmpdir(), "anchor-home-"));
  const revision = "0123456789abcdef0123456789abcdef01234567";
  const checkouts = path.join(home, ".cargo/git/checkouts");
  await mkdir(
    path.join(checkouts, "inference-9f0e1d2c", revision.slice(0, 7)),
    {
      recursive: true,
    },
  );
  await mkdir(path.join(checkouts, "inference-9f0e1d2c", "badc0de"), {
    recursive: true,
  });
  await mkdir(path.join(checkouts, "mlx-rs-1a2b3c4d", revision.slice(0, 7)), {
    recursive: true,
  });

  assert.equal(
    await locateInferenceCheckout(revision, home),
    path.join(checkouts, "inference-9f0e1d2c", revision.slice(0, 7)),
    "only a directory whose name prefixes THIS revision, under an inference remote, answers",
  );
  assert.equal(
    await locateInferenceCheckout("f".repeat(40), home),
    null,
    "a host holding some other revision resolves to nothing rather than to the wrong tree",
  );
  assert.equal(
    await locateInferenceCheckout(revision, path.join(home, "absent")),
    null,
  );
});

test("the inference pin is read from the inference remote alone", () => {
  const cargo = [
    'candle-gen = { git = "https://github.com/SceneWorks/inference", rev = "' +
      "a".repeat(40) +
      '" }',
    'mlx-rs = { git = "https://github.com/michaeltrefry/mlx-rs", rev = "' +
      "b".repeat(40) +
      '" }',
  ].join("\n");
  assert.equal(inferencePin(cargo), "a".repeat(40));
  assert.throws(
    () =>
      inferencePin(
        cargo +
          '\ncandle-gen-ltx = { git = "https://github.com/SceneWorks/inference", rev = "' +
          "c".repeat(40) +
          '" }',
      ),
    /distinct inference revisions/,
  );
});

// ── Epic 22505 feature-end fix round: allocator levels, underived reasons, component deltas ────

test("phase allocator levels are extracted exactly when the record reports all three", () => {
  const record = {
    observedMemory: {
      conditioning: { allocatorBytes: 1 },
      denoise: { allocatorBytes: 2 },
      decode: { allocatorBytes: 3 },
      overall: { allocatorBytes: 3 },
    },
  };
  assert.deepEqual(phaseAllocatorEnvelopes(record), { conditioning: 1, denoise: 2, decode: 3 });
  const partial = structuredClone(record);
  delete partial.observedMemory.denoise.allocatorBytes;
  assert.equal(phaseAllocatorEnvelopes(partial), null);
  const zeroed = structuredClone(record);
  zeroed.observedMemory.decode.allocatorBytes = 0;
  assert.equal(phaseAllocatorEnvelopes(zeroed), null);
});

test("an underived reason names the measured REGIME, never a missing geometry spread", () => {
  const candidate = (overrides) => ({
    modelId: "m",
    backend: "mlx",
    geometry: { frames: 1 },
    loadShape: "eager_materialization",
    measuredRegime: {
      staged: false,
      decodeTiled: false,
      attentionChunked: false,
      transformerWindowed: false,
    },
    transformerVariant: null,
    decoder: null,
    ...overrides,
  });
  // THE BORROWED-SLOPE REFUSAL IS GONE (sc-22666, epic 22657 E5). An MLX image anchor used to be
  // refused unless the model's OWN retained records varied geometry within a cell, because the
  // lane priced cells with per-pixel slopes fitted on some model's spread. The image law fits
  // nothing since sc-22663 — it decomposes THIS anchor's measured peaks against THIS contract's
  // component bytes — so a single-geometry anchor derives, and the reason no longer depends on the
  // corpus at all (the signature takes only the candidate).
  assert.equal(underivedReasonFor(candidate({})), null);
  assert.equal(
    underivedReasonFor.length,
    1,
    "the refusal's corpus inputs are gone with it",
  );
  // A deep measured regime still cannot upper-bound the ladder: that guard is about WHICH
  // composition was measured, not about fitting anything.
  assert.match(
    underivedReasonFor(
      candidate({
        measuredRegime: {
          staged: false,
          decodeTiled: true,
          attentionChunked: true,
          transformerWindowed: false,
        },
      }),
    ),
    /bounded rungs/,
  );
  assert.match(
    underivedReasonFor(candidate({ loadShape: "deferred_materialization" })),
    /bounded rungs/,
  );
  // An axis-free VIDEO anchor cannot answer the pipeline-keyed video law.
  assert.match(
    underivedReasonFor(candidate({ geometry: { frames: 145 } })),
    /pipeline axes/,
  );
  // A video anchor with stated axes takes no reason.
  assert.equal(
    underivedReasonFor(
      candidate({
        geometry: { frames: 145 },
        transformerVariant: "dev",
        decoder: "diffvae",
      }),
    ),
    null,
  );
  // A candle STILL anchor takes no reason at all: `isDerivable` already refused the compositions
  // the candle image law rejects, so every candle image anchor that exists derives.
  assert.equal(underivedReasonFor(candidate({ backend: "candle" })), null);
  // A candle VIDEO anchor is held to the same axis rule as MLX (sc-22736): the video law refuses
  // an axis-free row on both lanes, so the twelve Wan 2.2 / SCAIL-2 candle anchors carry the same
  // reason the MLX twelve do. Mutation this kills: the old `backend !== "mlx"` early return ahead
  // of the video branch, which emitted `null` for every candle video row.
  const candleWan = candidate({
    backend: "candle",
    geometry: { width: 1280, height: 720, frames: 81, fps: 16 },
    transformerVariant: null,
    decoder: null,
  });
  assert.match(underivedReasonFor(candleWan), /pipeline axes/);
  assert.equal(
    underivedReasonFor(candleWan),
    underivedReasonFor(candidate({ geometry: { frames: 81 } })),
    "one reason text on both lanes",
  );
  // ...and a candle video row WITH stated axes (the LTX-2.5 candle cells) still takes none.
  assert.equal(
    underivedReasonFor(
      candidate({
        backend: "candle",
        geometry: { frames: 145 },
        transformerVariant: "distilled",
        decoder: "conv",
      }),
    ),
    null,
  );
  // SW-F363: on an always-staging MLX engine the STAGED eager unbounded render is the widest one,
  // so it derives and the resident one (a render that cannot happen) does not; on any other
  // provider the staged render stays underived.
  const alwaysStaging = new Set(["always_stager"]);
  const staged = (provider) =>
    candidate({
      provider,
      measuredRegime: {
        staged: true,
        decodeTiled: false,
        attentionChunked: false,
        transformerWindowed: false,
      },
    });
  assert.equal(underivedReasonFor(staged("always_stager"), alwaysStaging), null);
  assert.match(underivedReasonFor(staged("other"), alwaysStaging), /bounded rungs/);
  assert.match(
    underivedReasonFor(candidate({ provider: "always_stager" }), alwaysStaging),
    /bounded rungs/,
  );
  // The default reads the shipped declaration, which names minimax_h3_image on MLX.
  assert.equal(underivedReasonFor(staged("minimax_h3_image")), null);
});

test("the LTX-2.5 component deltas are priced from the committed weights inventory, per tier and axis", async () => {
  const inventoryBody = await readFile(
    path.join(ROOT, LTX25_WEIGHTS_INVENTORY_PATH),
    "utf8",
  );
  const inventory = JSON.parse(inventoryBody);
  const rows = ltx25ComponentDeltas(inventoryBody, ["q4", "q8", "bf16"]);
  // 3 tiers x (2 variant targets + 2 decoder targets).
  assert.equal(rows.length, 12);
  for (const row of rows) {
    assert.equal(
      row.bytes,
      row.files.reduce((total, file) => total + inventory.files[file], 0),
      `${row.id}: bytes must be the sum of the shipped files it names`,
    );
    // A row is either a priced crossing (files, positive bytes) or an explicit ZERO crossing (no
    // files, no bytes). Bytes without files is the doctoring shape and never emitted.
    assert.equal(row.bytes > 0, row.files.length > 0, `${row.id}: bytes and files must agree`);
    assert.equal(row.source.path, LTX25_WEIGHTS_INVENTORY_PATH);
  }
  // The variant deltas are keyed on what the ENGINE materializes, not on the variant's name: the
  // capture arm pushes the distillation LoRA under the Dev arm and the production worker resolves
  // no adapter for LTX-2.5 distilled, so DEV prices the LoRA and DISTILLED crosses nothing. The
  // stock enhancer is inserted for both variants, so it appears in neither row.
  const byId = new Map(rows.map((row) => [row.id, row]));
  assert.deepEqual(byId.get("ltx_2_5:mlx:q4:transformer_variant:dev").files, [
    "distilled_lora/ltx-2.5-22b-distilled-lora-450-bf16.safetensors",
  ]);
  assert.deepEqual(byId.get("ltx_2_5:mlx:q4:transformer_variant:distilled").files, []);
  assert.equal(byId.get("ltx_2_5:mlx:q4:transformer_variant:distilled").bytes, 0);
  for (const row of rows) {
    assert.ok(
      !row.files.some((file) => file.startsWith("enhancer/")),
      `${row.id}: the enhancer is resident in both variants and crosses nothing`,
    );
  }
  // The table the rows are keyed on is the mirror the Rust cross-check compares to the engine.
  assert.deepEqual(
    LTX25_VARIANT_COMPONENTS.map(({ to, components }) => [to, components]),
    [
      ["dev", ["distilled_lora"]],
      ["distilled", []],
    ],
  );
  // The decoder deltas take the WIDER variant's files, so one row upper-bounds both variants.
  const convQ4 = byId.get("ltx_2_5:mlx:q4:decoder:conv");
  assert.equal(convQ4.files.length, 1);
  assert.ok(convQ4.files[0].endsWith("vae_decoder.safetensors"));
  const diffvaeQ4 = byId.get("ltx_2_5:mlx:q4:decoder:diffvae");
  assert.equal(diffvaeQ4.files.length, 2);
  // And the packaged store carries exactly these rows — the extractor and the artifact agree.
  const packagedStore = JSON.parse(await readFile(path.join(ROOT, STORE_PATH), "utf8"));
  assert.deepEqual(packagedStore.componentDeltas, rows);
});

// ---------------------------------------------------------------------------------------------
// sc-22738: a single-render VIDEO record carries no warm-pass figure, and anchors all the same.
// ---------------------------------------------------------------------------------------------

test("a video record with quality not_run, warmPasses 0 and no lifecycleWarm*/lifecycleClean* measurement anchors exactly like one that ran its warm passes", () => {
  const video = (overrides = {}) => record({
    id: "imc-single-render-video",
    target: {
      modelId: "minimax_h3", tier: "q4", mode: "text_to_video", provider: "minimax_h3",
      geometry: { width: 1024, height: 576, frames: 124 },
    },
    status: "runtime_complete",
    quality: {
      contract: "identical inputs; NOT MEASURED: no warm pass",
      result: "not_run", warmPasses: 0,
      maximumErrorThreshold: 0.03, meanErrorThreshold: 0.003, rootMeanSquareErrorThreshold: 0.003,
    },
    scenarios: [{ name: "warm_repeat", result: "not_run", reason: "sc-22738: one measured render" }],
    diagnostics: {
      measurements: [
        { name: "conditioningActivePeak", value: 1 },
        { name: "denoiseActivePeak", value: 2 },
        { name: "decodeActivePeak", value: 3 },
        { name: "overallAllocatorEnvelope", value: 10 },
        { name: "warmPasses", value: 0 },
        { name: "outputFps", value: 24 },
      ],
    },
    ...overrides,
  });
  const single = anchorCandidate(video(), corpus);
  assert.ok(single !== null, "one measured render is an anchor");
  assert.deepEqual(single.phaseActivePeakBytes, { conditioning: 1, denoise: 2, decode: 3 });
  assert.equal(single.overallAllocatorEnvelopeBytes, 10);
  // The same cell captured under the previous three-render contract prices identically: the
  // warm-pass figures were never an input to the anchor.
  const threeRender = anchorCandidate(video({
    quality: {
      contract: "identical inputs", identicalInputs: true, result: "passed",
      maximumError: 0, meanError: 0, rootMeanSquareError: 0,
      maximumErrorThreshold: 0.03, meanErrorThreshold: 0.003, rootMeanSquareErrorThreshold: 0.003,
    },
    scenarios: [{ name: "warm_repeat", result: "passed", reason: "two warm repeats reproduced the clip" }],
    diagnostics: {
      measurements: [
        { name: "conditioningActivePeak", value: 1 },
        { name: "denoiseActivePeak", value: 2 },
        { name: "decodeActivePeak", value: 3 },
        { name: "overallAllocatorEnvelope", value: 10 },
        { name: "lifecycleCleanWarmPeak", value: 9 },
        { name: "lifecycleWarmRepeatPeak", value: 9 },
        { name: "lifecycleWarmRepeatPostCleanupActive", value: 1 },
        { name: "outputFps", value: 24 },
      ],
    },
  }), corpus);
  assert.ok(threeRender !== null);
  const priced = ({ phaseActivePeakBytes, phaseAllocatorEnvelopeBytes, overallAllocatorEnvelopeBytes }) =>
    ({ phaseActivePeakBytes, phaseAllocatorEnvelopeBytes, overallAllocatorEnvelopeBytes });
  assert.deepEqual(priced(single), priced(threeRender), "the extractor reads no warm-pass figure");
});

test("every evidence pointer in the anchor store resolves inside the file it names", async () => {
  const store = JSON.parse(await readFile(path.join(ROOT, STORE_PATH), "utf8"));
  const documents = new Map();
  const pointers = [];
  const visit = (value) => {
    if (Array.isArray(value)) return value.forEach(visit);
    if (value === null || typeof value !== "object") return;
    if (typeof value.path === "string" && value.path.includes("#")) pointers.push(value.path);
    Object.values(value).forEach(visit);
  };
  visit(store);
  assert.ok(pointers.length > 0, "the store carries fragment evidence pointers");
  for (const pointer of pointers) {
    const [file, fragment] = pointer.split("#");
    if (!documents.has(file)) {
      documents.set(file, JSON.parse(await readFile(path.join(ROOT, file), "utf8")));
    }
    let node = documents.get(file);
    for (const segment of fragment.split("/")) {
      assert.ok(
        node !== null && typeof node === "object" && segment in node,
        `${pointer}: segment ${JSON.stringify(segment)} does not resolve`,
      );
      node = node[segment];
    }
  }
});

// SW-F363. A stop on a REGIME row is retained (tagged with its regime) and is retired only by a
// completed render of the SAME regime: an optimized render completing says nothing about whether
// the cell's own composition completes, and a base render says nothing about the LoRA row.
test("a regime row's stop is retired only by a completion of the same regime", () => {
  const regimeTarget = (anchorRegime) => ({
    modelId: "bernini", tier: "bf16", mode: "text_to_video", provider: "bernini", overlay: "none",
    geometry: { width: 848, height: 480, frames: 49 }, ...(anchorRegime ? { anchorRegime } : {}),
  });
  const bound = stop("exc-1", "2026-09-06T10:00:00.000Z", { target: regimeTarget("optimized") });
  const later = "2026-09-07T10:00:00.000Z";
  assert.deepEqual(retainExceededBounds([bound], [completion(later)]), [bound], "a base render keeps a regime stop");
  assert.deepEqual(
    retainExceededBounds([bound], [completion(later, { target: regimeTarget("optimized") })]),
    [],
    "a later completion of the same regime retires it",
  );
  const base = stop("exc-2", "2026-09-06T10:00:00.000Z");
  assert.deepEqual(
    retainExceededBounds([base], [completion(later, { target: regimeTarget("optimized") })]),
    [base],
    "a regime render never retires the cell's own stop",
  );
});

// SW-7418 (MMA-2): shape and invariant checks on the two-anchor schema fields (zero pinned counts).
test("every packaged image and video anchor carries model-quant identity, role, component bytes, and architecture facts", () => {
  const validRoles = new Set(["resident", "optimized", "resident_and_optimized", "interim"]);
  const allRows = [...store.anchors, ...(store.regimeAnchors ?? [])];
  assert.ok(allRows.length > 0, "store carries anchor rows");
  for (const row of allRows) {
    assert.equal(typeof row.modelQuantId, "string", `${row.id}: modelQuantId`);
    assert.ok(row.modelQuantId.startsWith(`${row.modelId}:${row.backend}:${row.tier}`), `${row.id}: modelQuantId prefix`);
    assert.ok(validRoles.has(row.anchorRole), `${row.id}: invalid anchorRole ${row.anchorRole}`);
    assert.equal(typeof row.implementedMeasures, "object", `${row.id}: implementedMeasures`);
    for (const flag of ["decodeTiled", "transformerWindowed", "staged", "attentionChunked"]) {
      assert.equal(typeof row.implementedMeasures[flag], "boolean", `${row.id}: implementedMeasures.${flag}`);
    }
    assert.equal(typeof row.componentBytes, "object", `${row.id}: componentBytes`);
    const total =
      row.componentBytes.conditioning +
      row.componentBytes.transformer +
      row.componentBytes.decoder;
    assert.ok(Number.isInteger(total) && total > 0, `${row.id}: positive componentBytes sum`);
    assert.equal(typeof row.architectureFacts, "object", `${row.id}: architectureFacts`);
    assert.ok(Object.keys(row.architectureFacts).length > 0, `${row.id}: non-empty architectureFacts`);
    if (row.modeComponentBytes !== undefined) {
      assert.equal(typeof row.modeComponentBytes, "object", `${row.id}: modeComponentBytes`);
      for (const [mode, bytes] of Object.entries(row.modeComponentBytes)) {
        assert.ok(mode.length > 0 && Number.isInteger(bytes) && bytes > 0, `${row.id}: modeComponentBytes.${mode}`);
      }
    }
  }
});

test("LTX-2.5 optimized evidence is classified against its exact transformer and decoder", async () => {
  const plan = JSON.parse(await readFile(path.join(ROOT, "config/memory-calibration-plan.json"), "utf8"));
  const candidate = { modelId: "ltx_2_5", backend: "candle", tier: "bf16", transformerVariant: "dev", decoder: "diffvae", provider: "ltx_2_5_distilled", mode: "text_to_video" };
  const measuredRegime = { staged: true, attentionChunked: true, decodeTiled: false, transformerWindowed: false };
  const byLane = implementedMeasuresByLane(matrix);
  const role = axes => classifyAnchorRole({
    measuredRegime,
    regime: "optimized",
    implementedMeasures: implementedMeasuresForCandidate({ ...candidate, ...axes }, plan, byLane),
  });
  assert.equal(role({}), "optimized");
  assert.equal(role({ decoder: "conv" }), "interim");
  assert.equal(role({ transformerVariant: "distilled" }), "interim");
  assert.equal(role({ transformerVariant: null, decoder: null }), "interim");
  assert.equal(role({ backend: "mlx", provider: "ltx_2_5" }), "optimized");
  assert.equal(classifyAnchorRole({
    measuredRegime: { ...measuredRegime, transformerWindowed: true },
    regime: "optimized",
    implementedMeasures: implementedMeasuresForCandidate(candidate, plan, byLane),
  }), "interim");
});

test("PR #3678 regression: implementedMeasures derives from typed SGA capabilities and keeps staging-only partial captures interim", async () => {
  // Unit check: when `resolvedMatrix.coverage` is absent (typed loadMemoryCatalog), the complete
  // implemented measure set comes from `resolvedMatrix.capabilities` (selectable staged residency
  // + applicable `class: "equivalent"` features), never from whichever subset a partial base
  // capture happened to engage.
  const syntheticMatrix = {
    models: [
      {
        id: "krea_2_raw",
        backends: ["candle"],
        resolvedRoutes: { candle: "krea_2_raw" },
      },
      {
        id: "staged_only_lane",
        backends: ["candle"],
        resolvedRoutes: { candle: "staged_only_lane" },
      },
      {
        id: "minimax_h3_image",
        backends: ["mlx"],
        resolvedRoutes: { mlx: "minimax_h3_image" },
      },
    ],
    capabilities: {
      candle: {
        routes: {
          krea_2_raw: {
            memory: { staged_residency_availability: "selectable" },
            features: [
              { feature_id: "bounded_decode", class: "equivalent", applicable: true },
              { feature_id: "bounded_attention", class: "equivalent", applicable: true },
              { feature_id: "block_residency", class: "equivalent", applicable: true },
              { feature_id: "cfg_zero_star", class: "recipe", applicable: true },
            ],
          },
          staged_only_lane: {
            memory: { staged_residency_availability: "selectable" },
            features: [
              { feature_id: "bounded_decode", class: "equivalent", applicable: false },
            ],
          },
        },
      },
      mlx: {
        routes: {
          minimax_h3_image: {
            memory: { staged_residency_availability: "unconditionally_engaged" },
            features: [],
          },
        },
      },
    },
  };
  const impl = implementedMeasuresByLane(syntheticMatrix, new Map());
  assert.deepEqual(impl.get("krea_2_raw:candle"), [
    "bounded_attention",
    "bounded_decode",
    "bounded_transformer_residency",
    "staged_residency",
  ]);
  assert.deepEqual(impl.get("staged_only_lane:candle"), ["staged_residency"]);
  assert.deepEqual(impl.get("minimax_h3_image:mlx"), []);

  // A staging-only capture on a lane supporting deeper equivalent features MUST stay `interim`
  // whether it is a base capture OR explicitly tagged `regime: "optimized"`, and its unoptimized
  // resident capture MUST stay `resident` (never `resident_and_optimized`).
  assert.equal(
    classifyAnchorRole({
      measuredRegime: { staged: true, decodeTiled: false, attentionChunked: false, transformerWindowed: false },
      regime: null,
      implementedMeasures: impl.get("krea_2_raw:candle"),
    }),
    "interim",
  );
  assert.equal(
    classifyAnchorRole({
      measuredRegime: { staged: true, decodeTiled: false, attentionChunked: false, transformerWindowed: false },
      regime: "optimized",
      implementedMeasures: impl.get("krea_2_raw:candle"),
    }),
    "interim",
  );
  assert.equal(
    classifyAnchorRole({
      measuredRegime: { staged: true, decodeTiled: true, attentionChunked: true, transformerWindowed: true },
      regime: "optimized",
      implementedMeasures: impl.get("krea_2_raw:candle"),
    }),
    "optimized",
  );
  assert.equal(
    classifyAnchorRole({
      measuredRegime: { staged: false, decodeTiled: false, attentionChunked: false, transformerWindowed: false },
      regime: "resident",
      implementedMeasures: impl.get("krea_2_raw:candle"),
    }),
    "resident",
  );
  // A staging-only capture on a lane that truly supports only selectable staging IS `optimized`.
  assert.equal(
    classifyAnchorRole({
      measuredRegime: { staged: true, decodeTiled: false, attentionChunked: false, transformerWindowed: false },
      regime: null,
      implementedMeasures: impl.get("staged_only_lane:candle"),
    }),
    "optimized",
  );
  // An unconditionally-staged lane with no further equivalent features is `resident_and_optimized`.
  assert.equal(
    classifyAnchorRole({
      measuredRegime: { staged: true, decodeTiled: false, attentionChunked: false, transformerWindowed: false },
      regime: null,
      implementedMeasures: impl.get("minimax_h3_image:mlx"),
      stagedResidencyUnconditional: true,
    }),
    "resident_and_optimized",
  );

  // Store checks:
  // 1) `krea_2_raw:candle:bf16` keeps its historical staging-only capture as `interim` and its
  //    resident capture as `resident`. The current native route stages unconditionally, so staging
  //    is part of its baseline rather than an independently selectable implemented measure.
  const kreaStaged = store.anchors.find(
    (row) => row.modelId === "krea_2_raw" && row.backend === "candle" && row.tier === "bf16",
  );
  const kreaResident = (store.regimeAnchors ?? []).find(
    (row) =>
      row.modelId === "krea_2_raw"
      && row.backend === "candle"
      && row.tier === "bf16"
      && row.regime === "resident",
  );
  assert.ok(kreaStaged, "packaged krea_2_raw:candle:bf16 staged base anchor");
  assert.ok(kreaResident, "packaged krea_2_raw:candle:bf16 resident regime anchor");
  assert.equal(kreaStaged.anchorRole, "interim");
  assert.deepEqual(kreaStaged.implementedMeasures, {
    decodeTiled: true,
    transformerWindowed: true,
    staged: false,
    attentionChunked: true,
  });
  assert.equal(kreaStaged.stagedResidencyRequired, true);
  assert.equal(kreaResident.anchorRole, "resident");

  // 2) `wan_2_2_i2v_14b:candle:bf16` keeps its staging-only capture (~48.68 GB) as `interim` and
  //    its resident capture (~91.93 GB) as `resident`, never `resident_and_optimized`. The current
  //    native route also stages unconditionally and declares three selectable measures.
  const wanStaged = store.anchors.find(
    (row) => row.modelId === "wan_2_2_i2v_14b" && row.backend === "candle" && row.tier === "bf16",
  );
  const wanResident = (store.regimeAnchors ?? []).find(
    (row) =>
      row.modelId === "wan_2_2_i2v_14b"
      && row.backend === "candle"
      && row.tier === "bf16"
      && row.regime === "resident",
  );
  assert.ok(wanStaged, "packaged wan_2_2_i2v_14b:candle:bf16 staged base anchor");
  assert.ok(wanResident, "packaged wan_2_2_i2v_14b:candle:bf16 resident regime anchor");
  assert.equal(wanStaged.anchorRole, "interim");
  assert.deepEqual(wanStaged.implementedMeasures, {
    decodeTiled: true,
    transformerWindowed: true,
    staged: false,
    attentionChunked: true,
  });
  assert.equal(wanStaged.stagedResidencyRequired, true);
  assert.equal(wanResident.anchorRole, "resident");
  assert.ok(
    wanStaged.phaseActivePeakBytes.denoise < wanResident.phaseActivePeakBytes.denoise,
    "staged denoise peak must be strictly smaller than resident denoise peak",
  );

  // 3) Keep validating the original staging-only capture after the complete capture replaces it
  //    in the packaged anchor store.
  const [historicCorpus] = await loadCorpora(ROOT, ["docs/calibration/sw-f398/flux2-dev-q4-mlx-optimized-evidence.json"]);
  const historic = anchorCandidate(historicCorpus.records[0], historicCorpus);
  assert.ok(historic);
  assert.equal(historic.regime, "optimized");
  assert.equal(historic.measuredRegime.staged, true);
  assert.equal(historic.measuredRegime.transformerWindowed, false);
  assert.equal(classifyAnchorRole({ ...historic, implementedMeasures: implementedMeasuresByLane(matrix).get("flux2_dev:mlx") }), "interim");

  const flux2Optimized = (store.regimeAnchors ?? []).find(
    (row) =>
      row.modelId === "flux2_dev"
      && row.backend === "mlx"
      && row.tier === "q4"
      && row.regime === "optimized",
  );
  assert.ok(flux2Optimized, "packaged flux2_dev:mlx:q4 explicit optimized regime anchor");
  assert.equal(flux2Optimized.anchorRole, "optimized");
  assert.equal(flux2Optimized.stagedResidencyRequired, true);
  assert.deepEqual(flux2Optimized.measuredRegime, {
    decodeTiled: true, transformerWindowed: true, staged: true, attentionChunked: true,
  });
});
