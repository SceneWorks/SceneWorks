import { existsSync, readdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, relative, resolve } from "node:path";
import process from "node:process";
import { fileURLToPath } from "node:url";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

const POSE_INDEX_FIXTURE = {
  poses: [
    {
      id: "standing_01",
      label: "Standing 01",
      category: "standing",
      preview: "poses/standing_01.png",
      keypoints: [[0.5, 0.2, 1]],
    },
    {
      id: "seated_01",
      label: "Seated 01",
      category: "seated",
      preview: "poses/seated_01.png",
      keypoints: [[0.5, 0.4, 1]],
    },
  ],
};

vi.mock("../api.js", async (original) => {
  const actual = await original();
  return {
    ...actual,
    apiFetch: vi.fn(async () => ({})),
    fetchResource: vi.fn(async (path) => {
      if (String(path).includes("poses/index.json")) {
        return { ok: true, json: async () => POSE_INDEX_FIXTURE };
      }
      return { ok: true, json: async () => ({}) };
    }),
  };
});

vi.mock("../api/films.js", () => ({
  getFilmRenderOptions: vi.fn(async () => ({
    selectedRegime: "recommended_turbo",
    recommendedTurbo: { available: true, adapterIds: ["wan_turbo_lora"], effectiveSteps: 8 },
    quality: { available: true, adapterIds: [], effectiveSteps: 30 },
    effective: { adapterIds: ["wan_turbo_lora"], effectiveSteps: 8 },
  })),
  previewFilmRenderOptions: vi.fn(async (_projectId, _filmId, draft) => ({
    selectedRegime: draft.renderRegime ?? "custom",
    recommendedTurbo: { available: true, adapterIds: ["wan_turbo_lora"], effectiveSteps: 8 },
    quality: { available: true, adapterIds: [], effectiveSteps: 30 },
    effective:
      draft.renderRegime === "quality"
        ? { adapterIds: [], effectiveSteps: 30 }
        : { adapterIds: ["wan_turbo_lora"], effectiveSteps: 8 },
  })),
}));

import React, { act } from "react";
import { createRoot } from "react-dom/client";
import { currentCandidate } from "../testUtils/catalogBaseline/candidate.js";
import { change, click, mount, reference } from "../testUtils/catalogBaseline/harness.jsx";
import {
  captureCharacterSurface,
  captureStructuredEditors,
  CHARACTER_STUDIO_SURFACES,
  PAT8_CHARACTER_STRUCTURED_BASE_COMMIT,
} from "../testUtils/pat8/captureCharacterStructured.jsx";
import { ENUMERATED_CUSTOM_RENDERERS, isEnumeratedCustomRenderer } from "./customRenderers.js";
import { GeneratedOptionControl, GeneratedOptionDisclosure } from "./GeneratedOptionControl.jsx";
import {
  createCharacterBuilderRenderer,
  createIrisRestoreRenderer,
  createLayoutEditorRenderer,
  createMossImageEditRenderer,
  createMossTensorRenderer,
  createNumberPairRenderer,
  createPhaseEditorRenderer,
  createPoseEditorRenderer,
  createPromptBatchRenderer,
  createSampleIndexRenderer,
  createStructuredPromptRenderer,
  createStructuredRendererRegistry,
} from "./structuredRenderers.jsx";
import { IMAGE_CUSTOM_RENDERERS } from "../screens/imageStudio/imageOptionRenderers.jsx";
import { IMAGE_OPTION_REGISTRY } from "./imageSchema.js";
import {
  CHARACTER_OPTION_REGISTRY,
  CHARACTER_UI_ONLY_SPECS,
  PRESET_EXTRA_SPECS,
  PRESET_OPTION_REGISTRY,
} from "./characterSchema.js";
import { FILM_RENDER_OPTION_REGISTRY, SAMPLE_INDEX_SPEC } from "./structuredSpecs.js";
import characterPanelSchema from "./characterPanelSchema.json";
import fullOptionPanelSchema from "./optionPanelSchema.json";
import { fromPromptBatchImport } from "../promptBatchIO.js";
import { parseCaption } from "../ideogramCaption.js";
import { MossTensorControls } from "../components/MossTensorControls.jsx";

const HERE = dirname(fileURLToPath(import.meta.url));
const WEB_SRC_DIR = resolve(HERE, "..");
const BASELINE_PATH = resolve(HERE, "../testUtils/pat8/characterAndStructuredBaseline.json");

function walkNonTestSourceFiles(dir) {
  const files = [];
  for (const entry of readdirSync(dir, { withFileTypes: true })) {
    const fullPath = resolve(dir, entry.name);
    if (entry.isDirectory()) {
      if (entry.name === "testUtils" || entry.name === "__tests__") continue;
      files.push(...walkNonTestSourceFiles(fullPath));
    } else if (/\.(?:js|jsx|ts|tsx)$/.test(entry.name) && !/\.(?:test|spec)\./.test(entry.name)) {
      files.push(fullPath);
    }
  }
  return files;
}

/**
 * Extracts `id` string literals from handwritten OptionSpec object literals
 * (`{ ... id: "...", ... ui: { ... } ... }`) at any nesting depth, ignoring comments.
 */
function findHandwrittenOptionSpecIds(source) {
  const ids = [];
  const frames = [];
  let inSingle = false;
  let inDouble = false;
  let inTemplate = false;
  let inLineComment = false;
  let inBlockComment = false;

  const pushChar = (ch) => {
    const top = frames[frames.length - 1];
    if (top && top.subDepth === 0) top.direct += ch;
  };

  for (let i = 0; i < source.length; i += 1) {
    const ch = source[i];
    const next = source[i + 1];

    if (inLineComment) {
      if (ch === "\n") inLineComment = false;
      continue;
    }
    if (inBlockComment) {
      if (ch === "*" && next === "/") {
        inBlockComment = false;
        i += 1;
      }
      continue;
    }
    if (inSingle) {
      pushChar(ch);
      if (ch === "\\" && next !== undefined) {
        pushChar(next);
        i += 1;
      } else if (ch === "'") {
        inSingle = false;
      }
      continue;
    }
    if (inDouble) {
      pushChar(ch);
      if (ch === "\\" && next !== undefined) {
        pushChar(next);
        i += 1;
      } else if (ch === '"') {
        inDouble = false;
      }
      continue;
    }
    if (inTemplate) {
      pushChar(ch);
      if (ch === "\\" && next !== undefined) {
        pushChar(next);
        i += 1;
      } else if (ch === "`") {
        inTemplate = false;
      }
      continue;
    }

    if (ch === "/" && next === "/") {
      inLineComment = true;
      i += 1;
      continue;
    }
    if (ch === "/" && next === "*") {
      inBlockComment = true;
      i += 1;
      continue;
    }
    if (ch === "'") {
      inSingle = true;
      pushChar(ch);
      continue;
    }
    if (ch === '"') {
      inDouble = true;
      pushChar(ch);
      continue;
    }
    if (ch === "`") {
      inTemplate = true;
      pushChar(ch);
      continue;
    }

    if (ch === "{") {
      const parent = frames[frames.length - 1];
      if (parent) {
        if (parent.subDepth === 0) parent.direct += "{";
        parent.subDepth += 1;
      }
      frames.push({ direct: "", subDepth: 0 });
      continue;
    }
    if (ch === "}") {
      const closed = frames.pop();
      const parent = frames[frames.length - 1];
      if (parent) {
        parent.subDepth = Math.max(0, parent.subDepth - 1);
        if (parent.subDepth === 0) parent.direct += "}";
      }
      if (closed) {
        const hasUiObject = /(?:^|[,\s])ui\s*:\s*\{/.test(closed.direct);
        if (hasUiObject) {
          const idMatch = closed.direct.match(/(?:^|[,\s])id\s*:\s*(['"`])([^'"`\r\n]+)\1/);
          if (idMatch) ids.push(idMatch[2]);
        }
      }
      continue;
    }
    if (ch === "(" || ch === "[") {
      const top = frames[frames.length - 1];
      if (top) {
        if (top.subDepth === 0) top.direct += ch;
        top.subDepth += 1;
      }
      continue;
    }
    if (ch === ")" || ch === "]") {
      const top = frames[frames.length - 1];
      if (top) {
        top.subDepth = Math.max(0, top.subDepth - 1);
        if (top.subDepth === 0) top.direct += ch;
      }
      continue;
    }

    pushChar(ch);
  }

  return ids;
}
const UPDATE = process.env.UPDATE_PAT8_BASELINE === "1";

function loadBaseline() {
  if (!existsSync(BASELINE_PATH)) return null;
  return JSON.parse(readFileSync(BASELINE_PATH, "utf8"));
}

beforeEach(() => {
  globalThis.IS_REACT_ACT_ENVIRONMENT = true;
  vi.spyOn(Date, "now").mockReturnValue(1794000000000);
  vi.spyOn(Math, "random").mockReturnValue(0.25);
  vi.stubGlobal("fetch", vi.fn(() => {
    throw new Error("PAT-8 tests must not fetch or execute a model");
  }));
});

afterEach(() => {
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

describe("PAT-8 pre-SW-7042 baseline preservation for Character Studio and structured editors", () => {
  const baseline = loadBaseline();

  it("captures or matches every Character Studio surface and enumerated structured editor against the pre-SW-7042 baseline", async () => {
    const catalog = currentCandidate();
    const capturedCharacter = {};
    for (const surface of CHARACTER_STUDIO_SURFACES) {
      const actual = await captureCharacterSurface(surface, catalog);
      capturedCharacter[surface.id] = actual;
      expect(actual.anglesCollapsedByDefault).toBe(true);
      expect(actual.posesCollapsedByDefault).toBe(true);
      expect(actual.anglesDefaultPayload?.mode).toBe("character_image");
      expect(actual.anglesDefaultPayload?.advanced?.angleSet).toBe(true);
      expect(actual.anglesMutatedPayload?.advanced?.steps).toBe(24);
      expect(actual.posesPayload?.advanced?.poses?.length).toBe(1);
      expect(actual.testDefaultPayload?.count).toBe(4);
      expect(actual.testMutatedPayload?.count).toBe(2);

      if (!UPDATE && baseline) {
        const expected = baseline.characterSurfaces?.[surface.id];
        expect(expected, `Missing baseline character surface ${surface.id}`).toBeDefined();
        expect(actual).toEqual(expected);
      }
    }

    expect(capturedCharacter["character:flux2_dev:linux"]?.controlScaleStructure).toEqual({
      tagName: "div",
      hasWeightRow: true,
      rowLabelTag: "span",
      rowLabelText: "Pose lock strength",
      valueText: "0.75",
      hintText:
        "How strongly the ControlNet locks the pose. Lower values allow more variation; higher values follow the pose more closely.",
      hintInsideLabel: false,
      inputAriaLabel: "Pose lock strength",
    });
    expect(capturedCharacter["character:flux2_dev:linux"]?.posesPayload?.advanced?.controlScale).toBe(0.75);
    expect(capturedCharacter["character:flux2_dev:linux"]?.posesMutatedControlScale).toEqual({
      valueText: "1.15",
      submittedValue: 1.15,
    });

    const capturedStructured = await captureStructuredEditors();
    expect(capturedStructured.mossImageEdit.collapsedByDefault).toBe(true);
    expect(capturedStructured.controlPanel.collapsedByDefault).toBe(true);
    expect(capturedStructured.presetAdvanced.managerDisclosure.collapsedByDefault).toBe(true);
    expect(capturedStructured.presetAdvanced.managerDisclosure.expandedAfterClick).toBe(true);
    expect(capturedStructured.presetAdvanced.managerDisclosure.expandedFieldLabels).toEqual(
      expect.arrayContaining(["Negative prompt", "Steps", "Sort order", "Derived modes"]),
    );
    expect(
      capturedStructured.presetAdvanced.initialControls.find((c) => c.label === "Derived modes")?.value,
    ).toBe("Text, Character");
    expect(capturedStructured.sampleIndex.notes.some((n) => n.includes("original output ordinal is 3"))).toBe(true);

    if (UPDATE) {
      const artifact = {
        baseCommit: PAT8_CHARACTER_STRUCTURED_BASE_COMMIT,
        characterSurfaces: capturedCharacter,
        structuredEditors: capturedStructured,
      };
      writeFileSync(BASELINE_PATH, `${JSON.stringify(artifact, null, 2)}\n`, "utf8");
    } else {
      expect(baseline).not.toBeNull();
      expect(baseline.baseCommit).toBe(PAT8_CHARACTER_STRUCTURED_BASE_COMMIT);
      expect(capturedStructured).toEqual(baseline.structuredEditors);
    }
  }, 60000);

  it("registers all OPT-5 structured custom renderers canonically and rejects unregistered names", () => {
    const requiredRenderers = [
      "phaseEditor",
      "poseEditor",
      "layoutEditor",
      "structuredPrompt",
      "ideogramCaption",
      "mossImageEdit",
      "mossTensor",
      "promptBatch",
      "sampleIndex",
      "numberPair",
      "irisRestore",
      "characterBuilder",
    ];
    for (const name of requiredRenderers) {
      expect(isEnumeratedCustomRenderer(name), `Renderer ${name} must be enumerated`).toBe(true);
      expect(ENUMERATED_CUSTOM_RENDERERS.has(name)).toBe(true);
    }

    // Image Studio's canonical registry covers its structured editors
    for (const name of [
      "phaseEditor",
      "poseEditor",
      "layoutEditor",
      "structuredPrompt",
      "ideogramCaption",
      "mossImageEdit",
      "promptBatch",
      "numberPair",
      "irisRestore",
    ]) {
      expect(typeof IMAGE_CUSTOM_RENDERERS[name]).toBe("function");
    }

    // Shared factory registry builds cleanly for all enumerated names and rejects unknown ones
    const Stub = () => null;
    const registry = createStructuredRendererRegistry({
      phaseEditor: createPhaseEditorRenderer(Stub),
      poseEditor: createPoseEditorRenderer(Stub),
      layoutEditor: createLayoutEditorRenderer(Stub),
      structuredPrompt: createStructuredPromptRenderer(Stub),
      ideogramCaption: createStructuredPromptRenderer(Stub),
      mossImageEdit: createMossImageEditRenderer(Stub),
      mossTensor: createMossTensorRenderer(Stub),
      promptBatch: createPromptBatchRenderer(Stub),
      sampleIndex: createSampleIndexRenderer(),
      numberPair: createNumberPairRenderer(),
      irisRestore: createIrisRestoreRenderer(Stub),
      characterBuilder: createCharacterBuilderRenderer(Stub),
    });
    expect(Object.keys(registry).sort()).toEqual(requiredRenderers.slice().sort());
    expect(() => createStructuredRendererRegistry({ rogueEditor: Stub })).toThrow(/Unregistered custom renderer/);

    // Domain schemas hydrate expected OptionSpecs without duplicating definitions
    expect(CHARACTER_OPTION_REGISTRY.byId("character.builder")?.ui?.renderer).toBe("characterBuilder");
    expect(CHARACTER_OPTION_REGISTRY.byId("advanced.poses")?.ui?.renderer).toBe("poseEditor");
    expect(PRESET_OPTION_REGISTRY.byId("preset.order")?.ui?.label).toBe("Sort order");
    expect(IMAGE_OPTION_REGISTRY.byId("advanced.flux3_layout")?.ui?.renderer).toBe("layoutEditor");
    expect(IMAGE_OPTION_REGISTRY.byId("advanced.structuredPrompt")?.ui?.renderer).toBe("ideogramCaption");

    // Native characterTest.* specs come straight from generated characterPanelSchema.json
    expect(characterPanelSchema.character.length).toBeGreaterThan(0);
    for (const nativeSpec of characterPanelSchema.character) {
      const hydrated = CHARACTER_OPTION_REGISTRY.require(nativeSpec.id);
      expect(hydrated.shape).toEqual(nativeSpec.shape);
      expect(hydrated.default).toEqual(nativeSpec.default);
      expect(hydrated.appliesWhen).toEqual(nativeSpec.appliesWhen);
      expect(hydrated.intent).toBe(nativeSpec.intent ?? "whatToMake");
      expect(hydrated.ui).toEqual(nativeSpec.ui);
    }

    // No handwritten UI-only spec may duplicate a native option exported in optionPanelSchema.json
    const nativeOptionIds = new Set(
      ["shared", "image", "video", "audio", "training", "character", "other"]
        .flatMap((bucket) => fullOptionPanelSchema[bucket] ?? [])
        .map((spec) => spec.id),
    );
    const uiOnlySpecs = [
      ...CHARACTER_UI_ONLY_SPECS,
      ...PRESET_EXTRA_SPECS,
      SAMPLE_INDEX_SPEC,
      ...FILM_RENDER_OPTION_REGISTRY.all(),
    ];
    for (const spec of uiOnlySpecs) {
      expect(
        nativeOptionIds.has(spec.id),
        `UI-only spec "${spec.id}" duplicates a native OptionSpec in optionPanelSchema.json`,
      ).toBe(false);
    }
  });

  it("consumes native IMAGE_OPTION_REGISTRY specs in MossImageEditControls, ControlPanel, and IrisRestoreControls and forbids handwritten native spec redeclarations across apps/web/src", () => {
    // Enriched native UiMeta arrives straight from generated imagePanelSchema.json / optionPanelSchema.json
    expect(IMAGE_OPTION_REGISTRY.require("advanced.mossImageEdit.reference_max_edge").ui).toMatchObject({
      label: "Reference maximum edge",
      renderer: "number",
      min: "16",
      max: "4096",
      step: "1",
    });
    expect(IMAGE_OPTION_REGISTRY.require("advanced.mossImageEdit.use_kv_cache").ui).toMatchObject({
      label: "Cache reference K/V",
      renderer: "checkbox",
    });
    expect(IMAGE_OPTION_REGISTRY.require("advanced.mossImageAdvanced").ui).toMatchObject({
      label: "MOSS edit tensors",
      renderer: "mossImageAdvanced",
    });
    expect(IMAGE_OPTION_REGISTRY.require("advanced.poses").ui).toMatchObject({
      label: "Poses",
      renderer: "poseEditor",
    });
    expect(IMAGE_OPTION_REGISTRY.require("advanced.controlScale").ui).toMatchObject({
      label: "Control strength",
      renderer: "range",
      min: "0",
      max: "2",
      step: "0.05",
    });
    expect(IMAGE_OPTION_REGISTRY.require("image.upscale.inputSizing").ui).toMatchObject({
      label: "Iris input sizing",
      renderer: "radioGroup",
    });
    expect(IMAGE_OPTION_REGISTRY.require("image.upscale.colorFix").ui).toMatchObject({
      label: "Colour correction",
      renderer: "checkbox",
    });

    // Swept consumers import IMAGE_OPTION_REGISTRY and look up native specs without redeclaring them
    const mossSrc = readFileSync(resolve(WEB_SRC_DIR, "components/MossImageEditControls.jsx"), "utf8");
    expect(mossSrc).toContain("IMAGE_OPTION_REGISTRY");
    expect(mossSrc).toContain('IMAGE_OPTION_REGISTRY.require("advanced.mossImageEdit.reference_max_edge")');
    expect(mossSrc).toContain('IMAGE_OPTION_REGISTRY.require("advanced.mossImageEdit.use_kv_cache")');
    expect(mossSrc).toContain('IMAGE_OPTION_REGISTRY.require("advanced.mossImageAdvanced")');
    expect(mossSrc).toContain('IMAGE_OPTION_REGISTRY.require("image.negativePrompt")');
    expect(findHandwrittenOptionSpecIds(mossSrc)).toEqual([]);

    const controlPanelSrc = readFileSync(resolve(WEB_SRC_DIR, "components/ControlPanel.jsx"), "utf8");
    expect(controlPanelSrc).toContain("IMAGE_OPTION_REGISTRY");
    expect(controlPanelSrc).toContain('IMAGE_OPTION_REGISTRY.require("advanced.poses")');
    expect(controlPanelSrc).toContain('IMAGE_OPTION_REGISTRY.require("advanced.controlScale")');
    expect(findHandwrittenOptionSpecIds(controlPanelSrc)).toEqual(["control.passthrough"]);

    const irisSrc = readFileSync(resolve(WEB_SRC_DIR, "components/IrisRestoreControls.jsx"), "utf8");
    expect(irisSrc).toContain("IMAGE_OPTION_REGISTRY");
    expect(irisSrc).toContain('IMAGE_OPTION_REGISTRY.require("image.upscale.inputSizing")');
    expect(irisSrc).toContain('IMAGE_OPTION_REGISTRY.require("image.upscale.colorFix")');
    expect(findHandwrittenOptionSpecIds(irisSrc)).toEqual([]);

    // Sanity-check the scanner itself catches both single-line and multi-line handwritten specs
    expect(
      findHandwrittenOptionSpecIds(
        'const A = { id: "advanced.mossImageEdit.reference_max_edge", ui: { label: "x", renderer: "number" } };\n' +
          'const B = {\n  ui: { label: "y", renderer: "range" },\n  id: "advanced.controlScale",\n};',
      ),
    ).toEqual(["advanced.mossImageEdit.reference_max_edge", "advanced.controlScale"]);

    // Repo-wide guard: zero non-test files in apps/web/src may handwrite a spec whose id exists in optionPanelSchema.json
    const nativeOptionIds = new Set(
      ["shared", "image", "video", "audio", "training", "character", "other"]
        .flatMap((bucket) => fullOptionPanelSchema[bucket] ?? [])
        .map((spec) => spec.id),
    );
    const duplicates = [];
    for (const filePath of walkNonTestSourceFiles(WEB_SRC_DIR)) {
      const source = readFileSync(filePath, "utf8");
      for (const specId of findHandwrittenOptionSpecIds(source)) {
        if (nativeOptionIds.has(specId)) {
          duplicates.push(`${relative(WEB_SRC_DIR, filePath)}: ${specId}`);
        }
      }
    }
    expect(duplicates).toEqual([]);
  });

  it("renders every structuredRenderers.jsx factory through GeneratedOptionControl with prop forwarding and callbacks", async () => {
    const received = {};
    const callbacks = {
      layout: vi.fn(),
      structuredPrompt: vi.fn(),
      ideogramCaption: vi.fn(),
      promptBatch: vi.fn(),
      phase: vi.fn(),
      poseToggle: vi.fn(),
      mossEdit: vi.fn(),
      mossTensor: vi.fn(),
      numberPair: vi.fn(),
      irisRestore: vi.fn(),
      characterBuilder: vi.fn(),
    };

    const FakeInfoTip = ({ label, children }) => (
      <span className="fake-infotip" data-label={label}>
        {children}
      </span>
    );
    const makeSpyEditor = (name, triggerProp, payload) =>
      function SpyEditor(props) {
        received[name] = props;
        return (
          <button
            data-testid={`spy-${name}`}
            onClick={() => props[triggerProp]?.(payload)}
            type="button"
          >
            {name}
          </button>
        );
      };

    const customRenderers = createStructuredRendererRegistry({
      layoutEditor: createLayoutEditorRenderer(makeSpyEditor("layoutEditor", "onChange", { regions: 2 })),
      structuredPrompt: createStructuredPromptRenderer(
        makeSpyEditor("structuredPrompt", "onChange", { caption: "studio" }),
      ),
      ideogramCaption: createStructuredPromptRenderer(
        makeSpyEditor("ideogramCaption", "onChange", { caption: "editorial" }),
      ),
      promptBatch: createPromptBatchRenderer(makeSpyEditor("promptBatch", "onSubmit", ["prompt-1"])),
      phaseEditor: createPhaseEditorRenderer(
        makeSpyEditor("phaseEditor", "onChange", [{ steps: 10 }]),
        FakeInfoTip,
      ),
      poseEditor: createPoseEditorRenderer(makeSpyEditor("poseEditor", "onToggle", "standing_01")),
      mossImageEdit: createMossImageEditRenderer(
        makeSpyEditor("mossImageEdit", "onChange", { detail: 0.8 }),
      ),
      mossTensor: createMossTensorRenderer(
        makeSpyEditor("mossTensor", "onChange", { output: "both" }),
      ),
      sampleIndex: createSampleIndexRenderer(),
      numberPair: createNumberPairRenderer(FakeInfoTip),
      irisRestore: createIrisRestoreRenderer(
        makeSpyEditor("irisRestore", "onChange", { enabled: true }),
      ),
      characterBuilder: createCharacterBuilderRenderer(
        makeSpyEditor("characterBuilder", "onSubmit", { name: "Hero" }),
      ),
    });

    const container = document.createElement("div");
    document.body.appendChild(container);
    const root = createRoot(container);
    try {
      await act(async () => {
        root.render(
          <div>
            <GeneratedOptionControl
              binding={{ className: "layout-wrap", disabled: true, value: { regions: 1 }, onChange: callbacks.layout }}
              customRenderers={customRenderers}
              spec={{ id: "test.layout", key: "layout", ui: { label: "Layout", renderer: "layoutEditor" } }}
            />
            <GeneratedOptionControl
              binding={{
                className: "structured-wrap",
                builderProps: { caption: "initial", onChange: callbacks.structuredPrompt },
              }}
              customRenderers={customRenderers}
              spec={{ id: "test.sp", key: "sp", ui: { label: "Structured", renderer: "structuredPrompt" } }}
            />
            <GeneratedOptionControl
              binding={{
                className: "ideogram-wrap",
                builderProps: { caption: "draft", onChange: callbacks.ideogramCaption },
              }}
              customRenderers={customRenderers}
              spec={{ id: "test.ideo", key: "ideo", ui: { label: "Caption", renderer: "ideogramCaption" } }}
            />
            <GeneratedOptionControl
              binding={{ batchProps: { prompts: ["a"], onSubmit: callbacks.promptBatch } }}
              customRenderers={customRenderers}
              spec={{ id: "test.batch", key: "batch", ui: { label: "Batch", renderer: "promptBatch" } }}
            />
            <GeneratedOptionControl
              binding={{ phases: [{ steps: 6 }], onChange: callbacks.phase }}
              customRenderers={customRenderers}
              spec={{ id: "test.phases", key: "phases", ui: { label: "Multi-phase", renderer: "phaseEditor" } }}
            />
            <GeneratedOptionControl
              binding={{ value: ["seated_01"], onToggle: callbacks.poseToggle }}
              customRenderers={customRenderers}
              spec={{ id: "test.poses", key: "poses", ui: { label: "Poses", renderer: "poseEditor" } }}
            />
            <GeneratedOptionControl
              binding={{
                className: "moss-wrap",
                mossAdvanced: { mode: "edit" },
                value: { steps: 12 },
                onChange: callbacks.mossEdit,
              }}
              customRenderers={customRenderers}
              spec={{ id: "test.mossEdit", key: "mossEdit", ui: { label: "MOSS Edit", renderer: "mossImageEdit" } }}
            />
            <GeneratedOptionControl
              binding={{ value: { output: "images" }, onChange: callbacks.mossTensor }}
              customRenderers={customRenderers}
              spec={{ id: "test.mossTensor", key: "mossTensor", ui: { label: "MOSS Tensor", renderer: "mossTensor" } }}
            />
            <GeneratedOptionControl
              binding={{ className: "custom-sample-note", batchCount: 4, value: 2 }}
              customRenderers={customRenderers}
              spec={{ id: "test.sampleIndex", key: "sampleIndex", ui: { label: "Sample", renderer: "sampleIndex" } }}
            />
            <GeneratedOptionControl
              binding={{
                value: "0.1, 0.9",
                placeholder: "0, 1",
                error: "Must be ordered",
                onChange: callbacks.numberPair,
              }}
              customRenderers={customRenderers}
              spec={{ id: "test.numberPair", key: "numberPair", ui: { label: "Guidance range", renderer: "numberPair" } }}
            />
            <GeneratedOptionControl
              binding={{ wrapperClassName: "custom-iris-wrap", idPrefix: "test-iris", disabled: false, onChange: callbacks.irisRestore }}
              customRenderers={customRenderers}
              spec={{ id: "test.iris", key: "iris", ui: { label: "Iris", renderer: "irisRestore" } }}
            />
            <GeneratedOptionControl
              binding={{ builderProps: { initialName: "Maya", onSubmit: callbacks.characterBuilder } }}
              customRenderers={customRenderers}
              spec={{ id: "test.builder", key: "builder", ui: { label: "Builder", renderer: "characterBuilder" } }}
            />
          </div>,
        );
      });

      // Verify prop forwarding and wrappers
      expect(container.querySelector(".layout-wrap [data-testid='spy-layoutEditor']")).toBeTruthy();
      expect(received.layoutEditor.disabled).toBe(true);
      expect(received.layoutEditor.value).toEqual({ regions: 1 });

      expect(container.querySelector(".structured-wrap [data-testid='spy-structuredPrompt']")).toBeTruthy();
      expect(received.structuredPrompt.caption).toBe("initial");

      expect(container.querySelector(".ideogram-wrap [data-testid='spy-ideogramCaption']")).toBeTruthy();
      expect(received.ideogramCaption.caption).toBe("draft");

      expect(received.promptBatch.prompts).toEqual(["a"]);

      expect(container.querySelector(".multiphase-section.span-full .badge")?.textContent).toBe("Experimental");
      expect(container.querySelector('.multiphase-section .fake-infotip[data-label="About Multi-phase"]')).toBeTruthy();
      expect(received.phaseEditor.phases).toEqual([{ steps: 6 }]);

      expect(received.poseEditor.selectedIds).toEqual(["seated_01"]);

      expect(container.querySelector(".moss-wrap [data-testid='spy-mossImageEdit']")).toBeTruthy();
      expect(received.mossImageEdit.advanced).toEqual({ mode: "edit" });
      expect(received.mossImageEdit.options).toEqual({ steps: 12 });

      expect(received.mossTensor.value).toEqual({ output: "images" });

      const sampleNote = container.querySelector("p.custom-sample-note");
      expect(sampleNote?.textContent).toContain("count (4)");
      expect(sampleNote?.textContent).toContain("original output ordinal is 3.");

      expect(container.querySelector(".custom-iris-wrap [data-testid='spy-irisRestore']")).toBeTruthy();
      expect(received.irisRestore.idPrefix).toBe("test-iris");

      expect(received.characterBuilder.initialName).toBe("Maya");

      // Trigger callbacks for every spy-backed factory
      for (const name of [
        "layoutEditor",
        "structuredPrompt",
        "ideogramCaption",
        "promptBatch",
        "phaseEditor",
        "poseEditor",
        "mossImageEdit",
        "mossTensor",
        "irisRestore",
        "characterBuilder",
      ]) {
        await click(container.querySelector(`[data-testid="spy-${name}"]`));
      }
      expect(callbacks.layout).toHaveBeenCalledWith({ regions: 2 });
      expect(callbacks.structuredPrompt).toHaveBeenCalledWith({ caption: "studio" });
      expect(callbacks.ideogramCaption).toHaveBeenCalledWith({ caption: "editorial" });
      expect(callbacks.promptBatch).toHaveBeenCalledWith(["prompt-1"]);
      expect(callbacks.phase).toHaveBeenCalledWith([{ steps: 10 }]);
      expect(callbacks.poseToggle).toHaveBeenCalledWith("standing_01");
      expect(callbacks.mossEdit).toHaveBeenCalledWith({ detail: 0.8 });
      expect(callbacks.mossTensor).toHaveBeenCalledWith({ output: "both" });
      expect(callbacks.irisRestore).toHaveBeenCalledWith({ enabled: true });
      expect(callbacks.characterBuilder).toHaveBeenCalledWith({ name: "Hero" });

      // Trigger numberPair input change & verify error alert rendering
      const numberPairInput = container.querySelector('input[placeholder="0, 1"]');
      expect(numberPairInput?.value).toBe("0.1, 0.9");
      expect(container.querySelector('[role="alert"]')?.textContent).toBe("Must be ordered");
      await change(numberPairInput, "0.2, 0.8");
      expect(callbacks.numberPair).toHaveBeenCalledWith("0.2, 0.8");
    } finally {
      await act(async () => root.unmount());
      container.remove();
    }
  });

  it("preserves Character Studio keyboard navigation, reference upload/import, and accessible names", async () => {
    const catalog = currentCandidate();
    const surface = CHARACTER_STUDIO_SURFACES[0];
    const instantId = catalog.models.find((m) => m.id === "instantid_realvisxl");
    const installedInstantId = { ...instantId, installState: "installed", cacheState: "complete", usable: true };
    const refEntry = {
      id: "baseline-reference",
      assetId: reference.id,
      asset: reference,
      approved: true,
      role: "reference",
    };
    const character = {
      id: "baseline-character",
      name: "Baseline Character",
      type: "person",
      description: "Warm smile",
      referenceAssetIds: [reference.id],
      references: [refEntry],
      approvedReferences: [refEntry],
      looks: [],
      loras: [],
      status: {},
    };
    const importedRef = { ...reference, id: "uploaded-ref-1", displayName: "Uploaded Ref" };
    const importAsset = vi.fn(async () => importedRef);
    const addCharacterReference = vi.fn(async () => ({ id: "link-1", assetId: importedRef.id, approved: true }));

    const mounted = await mount(
      catalog,
      surface,
      {},
      {
        characters: [character],
        selectedCharacter: character,
        models: [installedInstantId],
        imageModels: [installedInstantId],
        importAsset,
        addCharacterReference,
      },
    );

    try {
      // Roving-tabindex keyboard nav across the 5 workspace tabs
      const tabs = [...mounted.container.querySelectorAll('.character-tabs [role="tab"]')];
      expect(tabs.map((t) => t.textContent.trim())).toEqual(["Character", "Assets", "Angles", "Poses", "Test"]);
      expect(tabs[0].getAttribute("aria-selected")).toBe("true");
      expect(tabs[0].getAttribute("tabindex")).toBe("0");
      expect(tabs[1].getAttribute("tabindex")).toBe("-1");

      await act(async () => {
        tabs[0].dispatchEvent(new KeyboardEvent("keydown", { key: "ArrowRight", bubbles: true }));
      });
      expect(tabs[1].getAttribute("aria-selected")).toBe("true");

      await act(async () => {
        tabs[1].dispatchEvent(new KeyboardEvent("keydown", { key: "End", bubbles: true }));
      });
      expect(tabs[4].getAttribute("aria-selected")).toBe("true");

      await act(async () => {
        tabs[4].dispatchEvent(new KeyboardEvent("keydown", { key: "Home", bubbles: true }));
      });
      expect(tabs[0].getAttribute("aria-selected")).toBe("true");

      // Switch to Angles tab, upload a reference image, and verify importAsset + addCharacterReference
      await click(tabs[2]);
      const anglesPanel = mounted.container.querySelector("#character-panel-angles");
      const fileInput = anglesPanel.querySelector('input[type="file"]');
      expect(fileInput).toBeTruthy();
      const file = new File([new Uint8Array([1, 2, 3])], "portrait.png", { type: "image/png" });
      await act(async () => {
        Object.defineProperty(fileInput, "files", { value: [file], configurable: true });
        fileInput.dispatchEvent(new Event("change", { bubbles: true }));
      });
      expect(importAsset).toHaveBeenCalledTimes(1);
      expect(addCharacterReference).toHaveBeenCalledWith("baseline-character", {
        assetId: "uploaded-ref-1",
        approved: true,
        role: "angle-set-reference",
      });

      // Open CharacterAdvancedOptions disclosure and verify every visible control has an accessible name
      const toggle = anglesPanel.querySelector(".advanced-section-toggle");
      expect(toggle.getAttribute("aria-expanded")).toBe("false");
      await click(toggle);
      expect(toggle.getAttribute("aria-expanded")).toBe("true");

      const fields = [...anglesPanel.querySelectorAll("input:not([type=file]), select, textarea")];
      expect(fields.length).toBeGreaterThan(5);
      for (const field of fields) {
        const name =
          field.getAttribute("aria-label") ||
          field.labels?.[0]?.textContent?.trim() ||
          field.closest("label")?.textContent?.trim();
        expect(name, `Control ${field.tagName}[type=${field.type}] must have an accessible name`).toBeTruthy();
      }
    } finally {
      await mounted.close();
    }
  });

  it("preserves disclosure collapsed defaults and structured imports (JSON caption, prompt batch, NPY tensor)", async () => {
    // 1. Both GeneratedOptionDisclosure variants default collapsed (OPT-5)
    const container = document.createElement("div");
    document.body.appendChild(container);
    const root = createRoot(container);
    try {
      await act(async () => {
        root.render(
          <>
            <GeneratedOptionDisclosure summary="Details fold">
              <p>Hidden details body</p>
            </GeneratedOptionDisclosure>
            <GeneratedOptionDisclosure label="Section fold" variant="section">
              <p>Hidden section body</p>
            </GeneratedOptionDisclosure>
          </>,
        );
      });
      expect(container.querySelector("details").open).toBe(false);
      expect(container.querySelector(".advanced-section-toggle").getAttribute("aria-expanded")).toBe("false");
      expect(container.querySelector(".advanced-section-body")).toBeNull();

      await click(container.querySelector(".advanced-section-toggle"));
      expect(container.querySelector(".advanced-section-toggle").getAttribute("aria-expanded")).toBe("true");
      expect(container.querySelector(".advanced-section-body")?.textContent).toContain("Hidden section body");
    } finally {
      await act(async () => root.unmount());
      container.remove();
    }

    // 2. Ideogram structured caption JSON import & batch prompt JSON import
    const parsedCaption = parseCaption(
      JSON.stringify({
        high_level_description: "Editorial portrait",
        compositional_deconstruction: { background: "Warm studio backdrop", elements: [] },
      }),
    );
    expect(parsedCaption.error).toBeNull();
    expect(parsedCaption.caption.high_level_description).toBe("Editorial portrait");

    const parsedBatch = fromPromptBatchImport(
      JSON.stringify({
        schemaVersion: 1,
        name: "Lighting Test",
        prompts: ["{{subject}} soft key light"],
        variables: [{ key: "subject", values: ["ceramic vase"] }],
      }),
    );
    expect(parsedBatch.name).toBe("Lighting Test");
    expect(parsedBatch.prompts).toEqual(["{{subject}} soft key light"]);

    // 3. MossTensorControls NPY tensor file import
    const tensorContainer = document.createElement("div");
    document.body.appendChild(tensorContainer);
    const tensorRoot = createRoot(tensorContainer);
    const importedTensor = {
      id: "imported-tensor-1",
      type: "tensor",
      displayName: "noise.npy",
      tensor: { dtype: "float32", shape: [1, 16, 128, 128], byteLength: 2048, sha256: "b".repeat(64) },
    };
    const importAsset = vi.fn(async () => importedTensor);
    const onChange = vi.fn();
    try {
      await act(async () => {
        tensorRoot.render(
          <MossTensorControls assets={[]} importAsset={importAsset} onChange={onChange} value={{ output: "images" }} />,
        );
      });
      const fileInput = tensorContainer.querySelector('input[type="file"]');
      const npyFile = new File([new Uint8Array([0x93, 0x4e, 0x55, 0x4d, 0x50, 0x59])], "noise.npy");
      await act(async () => {
        Object.defineProperty(fileInput, "files", { value: [npyFile], configurable: true });
        fileInput.dispatchEvent(new Event("change", { bubbles: true }));
      });
      expect(importAsset).toHaveBeenCalledTimes(1);
      expect(tensorContainer.querySelector('[role="status"]')?.textContent).toContain("Tensor imported");
      const noiseSelect = [...tensorContainer.querySelectorAll("select")].find((s) =>
        s.closest("label")?.textContent?.includes("Explicit initial noise"),
      );
      await change(noiseSelect, "imported-tensor-1");
      expect(onChange).toHaveBeenCalled();
      expect(onChange.mock.calls.at(-1)[0].noise?.assetId).toBe("imported-tensor-1");
    } finally {
      await act(async () => tensorRoot.unmount());
      tensorContainer.remove();
    }
  });
});
