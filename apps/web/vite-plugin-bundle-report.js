import { brotliCompressSync, constants, gzipSync } from "node:zlib";

// Bundle budget policy (sc-24217; approved by Michael 2026-10-21). Limits live in
// bundle-budgets.json; every size is measured raw, gzip (level 9) and brotli (q11).
//
// Gates (the build fails when exceeded):
//   - `initial`: every entry chunk, its recursive static imports, emitted *.js
//     assets index.html fetches, and WASM assets reached by that graph.
//   - `lazyChunk`: EACH non-initial dynamic-entry chunk (a React.lazy screen, an
//     `await import()` target) together with its static closure minus the initial chunks,
//     i.e. what one lazy load actually fetches. Checked per chunk, not summed.
//   - `largestRoute`: the heaviest route family in `routeFamilies`, same closure rule.
//   - `largestRoute` also gates each form route plus validator bridge JS fetched on draft input.
//   - `initialExclusions`: named heavy domains must never appear in the initial graph.
// Telemetry (reported in dist/bundle-report.json, never a gate):
//   - `total`: every emitted JS chunk/asset and WASM asset. Growing the app with more lazy screens is
//     not a user-facing cost, so the aggregate is tracked but no longer fails the build.

export const routeFamilies = Object.freeze({
  "Image Studio": ["/src/screens/ImageStudio.jsx"],
  "Video Studio": ["/src/screens/VideoStudio.jsx"],
  "Audio Studio": ["/src/screens/AudioStudio.jsx"],
  Characters: ["/src/screens/CharacterStudio.jsx"],
  "Document Studio": ["/src/screens/DocumentStudio.jsx"],
  Training: ["/src/screens/TrainingStudio.jsx"],
  "Vector Studio": ["/src/screens/VectorStudio.jsx"],
  Presets: ["/src/screens/PresetManagerScreen.jsx"],
  "Pose Library": ["/src/screens/PoseLibraryScreen.jsx"],
  "Key Point Library": ["/src/screens/KeyPointLibraryScreen.jsx"],
  "Video Editor": ["/src/screens/EditorScreen.jsx"],
  "Image Editor": ["/src/screens/ImageEditor.jsx"],
  Queue: ["/src/screens/QueueScreen.jsx"],
  Models: ["/src/screens/ModelManagerScreen.jsx"],
  Settings: ["/src/screens/SettingsScreen.jsx"],
  Stats: ["/src/screens/StatsScreen.jsx"],
  Logs: ["/src/screens/LogsScreen.jsx"],
  Licenses: ["/src/screens/LicensesScreen.jsx"],
  "Setup Wizard": ["/src/screens/SetupWizard.jsx"],
  "Simple UI": ["/src/simple/SimpleShell.jsx"],
});

// These screens contact the server after a draft edit. Charge the bridge's
// dynamic JS to the interactive fetch as well as to its own lazy chunk.
const validatorFormRoutes = new Set([
  "Image Studio", "Video Studio", "Audio Studio", "Characters",
  "Document Studio", "Training", "Vector Studio", "Simple UI",
]);
const validatorModuleSuffixes = [
  "/src/portableValidation.js",
  "/src/portableValidationServer.js",
];

export const initialExclusions = Object.freeze({
  "Stats/Recharts": [
    "/src/screens/StatsScreen.jsx",
    "/node_modules/recharts/",
    "/node_modules/recharts-scale/",
    "/node_modules/victory-vendor/",
    "/node_modules/d3-",
  ],
  "Image Editor/Konva": [
    "/src/screens/ImageEditor.jsx",
    "/node_modules/konva/",
    "/node_modules/react-konva/",
    "/node_modules/react-reconciler/",
  ],
  "Licenses/license corpus": [
    "/src/screens/LicensesScreen.jsx",
    "/src/data/bundledLicenses.js",
    "/apps/desktop/licenses/",
  ],
  Models: ["/src/screens/ModelManagerScreen.jsx"],
  "Inactive studio families": [
    "/src/screens/ImageStudio.jsx",
    "/src/screens/VideoStudio.jsx",
    "/src/screens/AudioStudio.jsx",
    "/src/screens/CharacterStudio.jsx",
    "/src/screens/DocumentStudio.jsx",
    "/src/screens/TrainingStudio.jsx",
    "/src/screens/PresetManagerScreen.jsx",
    "/src/screens/PoseLibraryScreen.jsx",
    "/src/screens/KeyPointLibraryScreen.jsx",
    "/src/screens/EditorScreen.jsx",
  ],
  "Simple UI": ["/src/simple/SimpleShell.jsx", "/src/simple/studioParts.jsx"],
  "Setup Wizard": ["/src/screens/SetupWizard.jsx"],
  "Batch operations": ["/src/components/BatchOperationsPanel.jsx"],
  "Workflow replay offer": [
    "/src/components/WorkflowDropPanel.jsx",
    "/src/components/WorkflowDropHost.jsx",
    "/src/hooks/useWorkflowDrop.js",
    "/src/workflowReplayValidation.js",
  ],
  "Offline model catalog": ["/src/data/previewSupport.json"],
});

function normalize(value) {
  return String(value).replaceAll("\\", "/");
}

function compressedSizes(code) {
  const source = Buffer.from(code);
  return {
    rawBytes: source.byteLength,
    gzipBytes: gzipSync(source, { level: 9 }).byteLength,
    brotliBytes: brotliCompressSync(source, {
      params: { [constants.BROTLI_PARAM_QUALITY]: 11 },
    }).byteLength,
  };
}

function assetSource(asset) {
  return typeof asset.source === "string" ? asset.source : Buffer.from(asset.source);
}

function collectStaticChunks(startNames, chunks) {
  const collected = new Set();
  const pending = [...startNames];
  while (pending.length) {
    const fileName = pending.pop();
    if (collected.has(fileName) || !chunks.has(fileName)) {
      continue;
    }
    collected.add(fileName);
    pending.push(...chunks.get(fileName).imports);
  }
  return collected;
}

function withWasmAssets(names, wasmOwners) {
  const closure = new Set(names);
  for (const name of names) {
    for (const asset of wasmOwners.get(name) ?? []) closure.add(asset);
  }
  return closure;
}

function summarize(fileNames, chunkSizes) {
  const result = { rawBytes: 0, gzipBytes: 0, brotliBytes: 0 };
  for (const fileName of fileNames) {
    const size = chunkSizes.get(fileName);
    if (!size) continue;
    result.rawBytes += size.rawBytes;
    result.gzipBytes += size.gzipBytes;
    result.brotliBytes += size.brotliBytes;
  }
  return result;
}

function budgetViolations(label, actual, budget) {
  return Object.entries(budget)
    .filter(([metric, limit]) => actual[metric] > limit)
    .map(
      ([metric, limit]) =>
        `${label} ${metric} is ${actual[metric]} bytes (budget ${limit} bytes)`,
    );
}

export function buildBundleReport(bundle, budgets) {
  const chunks = new Map(
    Object.values(bundle)
      .filter((item) => item.type === "chunk")
      .map((chunk) => [chunk.fileName, chunk]),
  );
  // Vite's pre-paint theme bootstrap is emitted as a JavaScript asset rather
  // than a Rollup chunk. It is nevertheless fetched by index.html on first
  // paint, so include emitted *.js assets in the initial and total JS budgets.
  const scriptAssets = new Map(
    Object.values(bundle)
      .filter((item) => item.type === "asset" && item.fileName.endsWith(".js"))
      .map((asset) => [asset.fileName, asset]),
  );
  const wasmAssets = new Map(
    Object.values(bundle)
      .filter((item) => item.type === "asset" && item.fileName.endsWith(".wasm"))
      .map((asset) => [asset.fileName, asset]),
  );
  // Vite attaches importedAssets to a chunk when it emits `?url` assets. Inspect
  // the emitted code as well because some Rolldown versions inline the URL there
  // without populating that metadata. A WASM asset with no owner fails closed.
  const wasmOwners = new Map([...chunks].map(([fileName, chunk]) => [
    fileName,
    [...wasmAssets.keys()].filter((asset) =>
      chunk.viteMetadata?.importedAssets?.has?.(asset)
      || chunk.code.includes(asset),
    ),
  ]));
  const chunkSizes = new Map(
    [
      ...[...chunks].map(([fileName, chunk]) => [
        fileName,
        compressedSizes(chunk.code),
      ]),
      ...[...scriptAssets].map(([fileName, asset]) => [
        fileName,
        compressedSizes(assetSource(asset)),
      ]),
      ...[...wasmAssets].map(([fileName, asset]) => [
        fileName,
        compressedSizes(assetSource(asset)),
      ]),
    ],
  );
  const initialScripts = new Set([
    ...collectStaticChunks(
      [...chunks.values()].filter((chunk) => chunk.isEntry).map((chunk) => chunk.fileName),
      chunks,
    ),
    ...scriptAssets.keys(),
  ]);
  const initialNames = withWasmAssets(initialScripts, wasmOwners);

  const reportNames = new Set([
    ...chunks.keys(),
    ...scriptAssets.keys(),
    ...wasmAssets.keys(),
  ]);
  const routeMembership = new Map(
    [...reportNames].map((fileName) => [fileName, []]),
  );

  const routeChunks = {};
  const violations = [];
  for (const asset of wasmAssets.keys()) {
    if (![...wasmOwners.values()].some((owned) => owned.includes(asset))) {
      violations.push(`WASM asset ${asset} has no owning JavaScript chunk`);
    }
  }
  const initialModuleIds = [...initialNames].flatMap((fileName) =>
    Object.keys(chunks.get(fileName)?.modules ?? {}).map(normalize),
  );

  for (const [domain, excludedFragments] of Object.entries(initialExclusions)) {
    const leaked = initialModuleIds.find((moduleId) =>
      excludedFragments.some((fragment) => moduleId.includes(fragment)),
    );
    if (leaked) {
      violations.push(`${domain} leaked into the initial Assets graph via ${leaked}`);
    }
  }

  for (const [route, moduleSuffixes] of Object.entries(routeFamilies)) {
    const starts = [...chunks.values()]
      .filter((chunk) =>
        Object.keys(chunk.modules).some((moduleId) =>
          moduleSuffixes.some((suffix) => normalize(moduleId).endsWith(suffix)),
        ),
      )
      .map((chunk) => chunk.fileName);
    if (!starts.length) {
      violations.push(`${route} did not produce a route chunk`);
      continue;
    }
    const loaded = withWasmAssets(collectStaticChunks(starts, chunks), wasmOwners);
    for (const initialName of initialNames) loaded.delete(initialName);
    for (const fileName of loaded) routeMembership.get(fileName)?.push(route);
    routeChunks[route] = {
      entryChunks: starts.sort(),
      chunks: [...loaded].sort(),
      ...summarize(loaded, chunkSizes),
    };
  }

  const validatorStarts = [...chunks.values()]
    .filter((chunk) => Object.keys(chunk.modules).some((moduleId) =>
      validatorModuleSuffixes.some((suffix) => normalize(moduleId).endsWith(suffix))))
    .map((chunk) => chunk.fileName);
  const validatorLoaded = withWasmAssets(collectStaticChunks(validatorStarts, chunks), wasmOwners);
  for (const initialName of initialNames) validatorLoaded.delete(initialName);
  const interactiveRoutes = {};
  for (const route of validatorFormRoutes) {
    if (!routeChunks[route]) continue;
    const loaded = new Set([...routeChunks[route].chunks, ...validatorLoaded]);
    interactiveRoutes[route] = { chunks: [...loaded].sort(), ...summarize(loaded, chunkSizes) };
  }
  const largestInteractiveRoute = Object.entries(interactiveRoutes).reduce(
    (largest, [route, values]) =>
      values.gzipBytes > largest.gzipBytes ? { route, ...values } : largest,
    { route: null, rawBytes: 0, gzipBytes: 0, brotliBytes: 0, chunks: [] },
  );

  const allNames = reportNames;
  const initial = {
    chunks: [...initialNames].sort(),
    ...summarize(initialNames, chunkSizes),
  };
  const total = {
    chunks: [...allNames].sort(),
    ...summarize(allNames, chunkSizes),
  };
  // Per-lazy-chunk budget: each dynamic entry that is not already part of the initial
  // graph, measured with its static closure minus initial chunks (the largestRoute rule).
  const lazyChunks = {};
  for (const lazy of chunks.values()) {
    if (!lazy.isDynamicEntry || initialNames.has(lazy.fileName)) continue;
    const loaded = withWasmAssets(collectStaticChunks([lazy.fileName], chunks), wasmOwners);
    for (const initialName of initialNames) loaded.delete(initialName);
    lazyChunks[lazy.fileName] = {
      chunks: [...loaded].sort(),
      ...summarize(loaded, chunkSizes),
    };
  }
  const largestLazyChunk = Object.entries(lazyChunks).reduce(
    (largest, [fileName, values]) =>
      values.gzipBytes > largest.gzipBytes ? { fileName, ...values } : largest,
    { fileName: null, rawBytes: 0, gzipBytes: 0, brotliBytes: 0, chunks: [] },
  );

  const largestRoute = Object.entries(routeChunks).reduce(
    (largest, [route, values]) =>
      values.gzipBytes > largest.gzipBytes ? { route, ...values } : largest,
    { route: null, rawBytes: 0, gzipBytes: 0, brotliBytes: 0, chunks: [] },
  );

  // Every gated budget must be present; a missing one fails closed with a named violation.
  // `total` is telemetry only (see the policy note at the top of this file).
  for (const name of ["initial", "lazyChunk", "largestRoute"]) {
    if (!budgets[name]) violations.push(`bundle-budgets.json is missing the ${name} budget`);
  }
  if (budgets.initial) {
    violations.push(...budgetViolations("Initial JavaScript", initial, budgets.initial));
  }
  if (budgets.lazyChunk) {
    for (const [fileName, values] of Object.entries(lazyChunks)) {
      violations.push(
        ...budgetViolations(`Lazy chunk (${fileName})`, values, budgets.lazyChunk),
      );
    }
  }
  if (budgets.largestRoute) {
    violations.push(
      ...budgetViolations(
        `Largest route (${largestRoute.route ?? "none"})`,
        largestRoute,
        budgets.largestRoute,
      ),
    );
    violations.push(...budgetViolations(
      `Largest interactive route (${largestInteractiveRoute.route ?? "none"})`,
      largestInteractiveRoute,
      budgets.largestRoute,
    ));
  }

  return {
    schemaVersion: 2,
    initial,
    routes: routeChunks,
    interactiveRoutes,
    lazyChunks,
    largestLazyChunk,
    total,
    largestRoute,
    largestInteractiveRoute,
    chunks: [...allNames]
      .map((fileName) => {
        const chunk = chunks.get(fileName);
        return {
          fileName,
          name: chunk?.name ?? fileName,
          type: chunk ? "chunk" : fileName.endsWith(".wasm") ? "wasm" : "asset",
          entry: Boolean(chunk?.isEntry),
          initial: initialNames.has(fileName),
          routes: routeMembership.get(fileName).sort(),
          ...chunkSizes.get(fileName),
        };
      })
      .sort((left, right) => left.fileName.localeCompare(right.fileName)),
    budgets,
    violations,
  };
}

export default function bundleReportPlugin({ budgets }) {
  let violations = [];

  return {
    name: "sceneworks-bundle-report",
    generateBundle(_options, bundle) {
      const report = buildBundleReport(bundle, budgets);
      violations = report.violations;
      this.emitFile({
        type: "asset",
        fileName: "bundle-report.json",
        source: `${JSON.stringify(report, null, 2)}\n`,
      });
    },
    writeBundle() {
      if (violations.length) {
        this.error(`Bundle budget failed:\n- ${violations.join("\n- ")}`);
      }
    },
  };
}
