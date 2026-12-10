import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";

import { defineConfig } from "vite";

import cspPlugin from "./vite-plugin-csp.js";
import precompressPlugin from "./vite-plugin-precompress.js";
import bundleReportPlugin from "./vite-plugin-bundle-report.js";
import themeInitPlugin from "./vite-plugin-theme-init.js";
import editorGuidesPlugin from "./vite-plugin-editor-guides.js";

// Expose the product version (kept in lockstep across the repo's package.json /
// tauri.conf.json by scripts/sync-version.mjs) to the frontend as a build-time
// constant. Reading package.json here works in both the desktop shell and the
// remote-LAN browser (epic 4484), where window.__TAURI__ / getVersion() is
// unavailable — see the sidebar footer in App.jsx.
const pkg = JSON.parse(
  readFileSync(fileURLToPath(new URL("./package.json", import.meta.url)), "utf8"),
);
const bundleBudgets = JSON.parse(
  readFileSync(fileURLToPath(new URL("./bundle-budgets.json", import.meta.url)), "utf8"),
);

// The About → Licenses screen (sc-3778) imports the bundled-license corpus
// directly from apps/desktop/licenses/ (single source of truth, no second copy).
// That dir is outside the web project root, so the dev server / vitest module
// loader would deny it unless it's on server.fs.allow. (The production embedded
// build resolves these via rollup and isn't gated by this.)
const licensesDir = fileURLToPath(new URL("../desktop/licenses", import.meta.url));
const webRoot = fileURLToPath(new URL(".", import.meta.url));

export default defineConfig(() => ({
  // Generate the pre-paint /theme-init.js from src/accents.js at dev/build time
  // (single source of truth for the accent-id list). See vite-plugin-theme-init.js.
  plugins: [
    cspPlugin(),
    themeInitPlugin(),
    editorGuidesPlugin(),
    bundleReportPlugin({ budgets: bundleBudgets }),
    precompressPlugin(),
  ],
  // Matches the existing import.meta.env.VITE_* convention (see api.js). Defining
  // the specific key keeps it lint-safe (no bare global) under no-undef.
  define: {
    "import.meta.env.VITE_APP_VERSION": JSON.stringify(pkg.version),
  },
  // react-konva pulls its own react-reconciler; without deduping, Vite's dep
  // optimizer can hand it a second React copy, tripping "Invalid hook call /
  // cannot read useRef of null" when the canvas <Stage> mounts. Force a single
  // React and pre-bundle the canvas deps against it.
  resolve: {
    dedupe: ["react", "react-dom"],
  },
  // Keep the already-eager shared UI modules together. Without this grouping the
  // asset-search ownership split fragments the initial closure into many small
  // chunks, increasing its compressed size beyond the existing first-paint budget.
  // Keep App with its eager shared modules to avoid an extra compressed boundary.
  // pollJob is pinned because the studios share it; since the prompt runners load lazily
  // (SW-F404), nothing eager imports it, and unpinned it became one more chunk every studio fetches.
  build: { rolldownOptions: { output: { manualChunks(id) {
    if (/\/src\/(?:context\/AppContext|api\/client|components\/(?:Modal|Icons|WorkerProgressCard|audioTakeParts)|validation\/Validation|(?:App|appConfirm|assetActions|generationQuality|audioContext|characterMembership|formatting|imageJobs|modelEligibility|mossImage|pollJob|portableValidationState|presetUtils|uiPreferences|workflowEmbedPreferences|workflowShare)|hooks\/(?:usePreviewArrowNavigation|usePortableFeedback))\.[jt]sx?$/.test(id)) return "app-shared";
    if (/\/src\/(?:optionPanels\/(?:GeneratedOptionControl|GeneratedOptionPanel|customRenderers|effects|predicates|registry|structuredRenderers)|components\/AdvancedSection)\.[jt]sx?$/.test(id)) return "option-panels";
    // HelpLink (SW-7504) gets its own small chunk. Left alone it joins studio-shared with
    // InfoTip, so a page that only links to help (Licenses, the setup wizard) would load all
    // of studio-shared (about 29 KB gzip) for one link.
    if (/\/src\/help\/HelpLink\.jsx$/.test(id)) return "help-link";
    if (/\/src\/(?:components\/(?:generationStudio|StudioFields|WorkPanel|FitModeControl|InfoTip|LoraPickerList|ModelAvailabilityGate|RefinePromptControl|RequiredModelsNotice)|hooks\/(?:useSamplerControls|useHostMemory)|(?:samplerOptions|lossyAttention|studioDefaults|recipeFields|styleComposer|fitMode))\.[jt]sx?$/.test(id)) return "studio-shared";
  } } } },
  optimizeDeps: {
    include: ["react", "react-dom", "react-dom/client", "konva", "react-konva"],
  },
  test: {
    setupFiles: ["./test/setup-options-server.js"],
  },
  server: {
    headers: {
      "Cache-Control": "no-store",
    },
    fs: {
      // Do not use Vite's default workspace-root allowance: a LAN-opted dev
      // server must not turn the checkout into an /@fs/ download surface. The
      // web root and production license corpus are the only exposed roots.
      // Drift guards read their repository inputs directly with Node rather
      // than widening the configuration shared by every Vite server.
      allow: [
        webRoot,
        licensesDir,
      ],
    },
  },
}));
