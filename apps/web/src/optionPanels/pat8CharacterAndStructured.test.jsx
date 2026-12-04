import { existsSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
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
import { GeneratedOptionDisclosure } from "./GeneratedOptionControl.jsx";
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
import { CHARACTER_OPTION_REGISTRY, PRESET_OPTION_REGISTRY } from "./characterSchema.js";
import { fromPromptBatchImport } from "../promptBatchIO.js";
import { parseCaption } from "../ideogramCaption.js";
import { MossTensorControls } from "../components/MossTensorControls.jsx";

const HERE = dirname(fileURLToPath(import.meta.url));
const BASELINE_PATH = resolve(HERE, "../testUtils/pat8/characterAndStructuredBaseline.json");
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

    const capturedStructured = await captureStructuredEditors();
    expect(capturedStructured.mossImageEdit.collapsedByDefault).toBe(true);
    expect(capturedStructured.controlPanel.collapsedByDefault).toBe(true);
    expect(capturedStructured.presetAdvanced.managerDisclosure.collapsedByDefault).toBe(true);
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
