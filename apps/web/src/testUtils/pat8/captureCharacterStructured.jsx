// PAT-8 control-inventory and behavioral observation helper for Character Studio and
// enumerated structured editors (SW-7042).
// Captured BEFORE migrating these surfaces (at base commit 45e1691a1f42f21f757e4a9f42085cdeb0c48d41)
// so post-migration tests prove exact preservation of submissions, imports, defaults,
// collapsed disclosures, and accessibility.
import React, { act, useState } from "react";
import { createRoot } from "react-dom/client";
import { vi } from "vitest";
import { currentCandidate } from "../catalogBaseline/candidate.js";
import { change, click, controls, mount, reference } from "../catalogBaseline/harness.jsx";
import { MultiPhaseEditor } from "../../components/MultiPhaseEditor.jsx";
import { PoseLibraryPicker } from "../../components/PoseLibraryPicker.jsx";
import { Flux3LayoutEditor } from "../../components/Flux3LayoutEditor.jsx";
import StructuredPromptBuilder from "../../components/StructuredPromptBuilder.jsx";
import { MossImageEditControls } from "../../components/MossImageEditControls.jsx";
import BatchPromptPanel from "../../components/BatchPromptPanel.jsx";
import { WorkflowDropPanel } from "../../components/WorkflowDropPanel.jsx";
import { ControlPanel } from "../../components/ControlPanel.jsx";
import { IrisRestoreControls } from "../../components/IrisRestoreControls.jsx";
import { FilmRenderOptions } from "../../components/editor/FilmRenderOptions.jsx";
import { PresetAdvancedSection } from "../../screens/presets/PresetAdvancedSection.jsx";
import { PresetManagerScreen } from "../../screens/PresetManagerScreen.jsx";
import { AppContext } from "../../context/AppContext.js";
import { emptyCaption, validateCaption } from "../../ideogramCaption.js";
import { mossAdvancedDefaults } from "../../mossImageAdvanced.js";
import { fromPromptBatchImport } from "../../promptBatchIO.js";

export const PAT8_CHARACTER_STRUCTURED_BASE_COMMIT = "45e1691a1f42f21f757e4a9f42085cdeb0c48d41";

export const CHARACTER_STUDIO_SURFACES = [
  {
    id: "character:instantid:linux",
    platform: "linux",
    studio: "character",
    model: "instantid_realvisxl",
    extraModels: ["qwen_image_edit_2511_lightning", "z_image_turbo", "pid_sdxl"],
  },
  {
    id: "character:flux2_klein:macos",
    platform: "macos",
    studio: "character",
    model: "flux2_klein_9b",
    extraModels: ["qwen_image_edit_2511_lightning", "z_image_turbo"],
  },
  {
    id: "character:flux2_dev:linux",
    platform: "linux",
    studio: "character",
    model: "flux2_dev",
    extraModels: ["qwen_image_edit_2511_lightning", "z_image_turbo", "pid_flux2"],
  },
];

const clean = (value) => String(value ?? "").replace(/\s+/g, " ").trim();

function summarizeControl(control) {
  const entry = {
    role: control.role,
    label: control.label,
    value: control.value,
    disabled: control.disabled,
  };
  if (control.min != null) entry.min = control.min;
  if (control.max != null) entry.max = control.max;
  if (control.step != null) entry.step = control.step;
  if (control.disabledReason) entry.disabledReason = control.disabledReason;
  if (control.tooltip) entry.tooltip = control.tooltip;
  if (control.options) {
    entry.options = control.options.map((option) => ({
      id: option.id,
      label: option.label,
      ...(option.disabled ? { disabled: true } : {}),
    }));
  }
  return entry;
}

function fieldControls(container, persistenceKey = null) {
  return controls(container, persistenceKey)
    .filter((control) => control.role !== "button" && control.role !== "tab")
    .map(summarizeControl);
}

function installedModel(model, platform) {
  const variants = [...new Set((model.downloads ?? []).map((d) => d.variant).filter(Boolean))];
  const converted =
    model.mlx?.requiresConversion &&
    (platform === "macos" || ["flux2_klein_diffusers", "supra2_img"].includes(model.mlx.converter));
  return {
    ...model,
    installState: "installed",
    cacheState: "complete",
    usable: true,
    minQualityTier: model.mlx?.minQualityTier,
    hasVariantMatrix: variants.length > 1,
    variants: variants.map((variant) => ({ variant, installState: "installed" })),
    ...(converted ? { mlxInstallState: "installed", mlxConversionState: "converted" } : {}),
  };
}

function findTab(container, label) {
  return [...container.querySelectorAll('[role="tab"]')].find((node) => clean(node.textContent) === label);
}

function findButton(container, pattern) {
  return [...container.querySelectorAll("button")]
    .filter((node) => !node.closest("[hidden]"))
    .find((node) => pattern.test(clean(node.textContent)));
}

export async function captureCharacterSurface(surface, catalog = currentCandidate()) {
  const wantedIds = [surface.model, ...(surface.extraModels ?? [])];
  const installedModels = wantedIds
    .map((id) => catalog.models.find((m) => m.id === id))
    .filter(Boolean)
    .map((m) => installedModel(m, surface.platform));
  const imageModels = installedModels.filter((m) => m.type === "image");

  const refEntry = {
    id: "baseline-reference",
    assetId: reference.id,
    asset: reference,
    approved: true,
    role: "reference",
  };
  const lookEntry = {
    id: "look-studio",
    name: "Studio Look",
    description: "Neutral lighting",
    approvedReferenceIds: [reference.id],
    recipeSettings: {},
  };
  const character = {
    id: "baseline-character",
    name: "Baseline Character",
    type: "person",
    description: "Warm smile, dark jacket",
    referenceAssetIds: [reference.id],
    references: [refEntry],
    approvedReferences: [refEntry],
    looks: [lookEntry],
    loras: [],
    status: {},
  };

  const characterMutations = [];
  const mounted = await mount(
    catalog,
    surface,
    {},
    {
      characters: [character],
      selectedCharacter: character,
      models: installedModels,
      imageModels,
      updateCharacter: vi.fn(async (id, patch) => {
        characterMutations.push({ kind: "updateCharacter", id, patch: JSON.parse(JSON.stringify(patch)) });
        return { ...character, ...patch };
      }),
      addCharacterReference: vi.fn(async (id, payload) => {
        characterMutations.push({ kind: "addCharacterReference", id, payload: JSON.parse(JSON.stringify(payload)) });
        return { id: "added-ref", ...payload };
      }),
      createCharacterLook: vi.fn(async (id, payload) => {
        characterMutations.push({ kind: "createCharacterLook", id, payload: JSON.parse(JSON.stringify(payload)) });
        return { id: "new-look", ...payload };
      }),
    },
  );
  const { container, calls, close } = mounted;

  try {
    const tabList = [...container.querySelectorAll('.character-tabs [role="tab"]')].map((tab) => ({
      label: clean(tab.textContent),
      selected: tab.getAttribute("aria-selected"),
      tabIndex: tab.getAttribute("tabindex"),
    }));

    // 1. Character tab controls + save submission
    const characterPanel = container.querySelector("#character-panel-character");
    const characterControls = fieldControls(characterPanel);
    const nameInput = [...characterPanel.querySelectorAll("input")].find(
      (node) => clean(node.closest("label")?.textContent) === "Name",
    );
    await change(nameInput, "Elena Vance");
    const saveBtn = findButton(characterPanel, /^Save$/);
    await click(saveBtn);

    // 2. Angles tab: default collapsed disclosure, expanded controls, default & mutated submit
    await click(findTab(container, "Angles"));
    const anglesPanel = container.querySelector("#character-panel-angles");
    const anglesToggle = anglesPanel.querySelector(".advanced-section-toggle");
    const anglesCollapsedByDefault =
      anglesToggle?.getAttribute("aria-expanded") === "false" &&
      anglesPanel.querySelector(".advanced-section-body") === null;

    calls.length = 0;
    const generateAnglesBtn = findButton(anglesPanel, /^Generate angle set/);
    await click(generateAnglesBtn);
    const anglesDefaultPayload = calls.length ? calls[0].payload : null;

    await click(anglesToggle);
    const anglesExpandedControls = fieldControls(anglesPanel);
    const angleStepsInput = [...anglesPanel.querySelectorAll('input[type="number"]')].find((node) =>
      clean(node.closest("label")?.textContent).startsWith("Steps"),
    );
    if (angleStepsInput) {
      await change(angleStepsInput, "24");
    }
    const pidBox = anglesPanel.querySelector(".pid-decoder-toggle input[type=checkbox]");
    if (pidBox) {
      await click(pidBox);
    }
    calls.length = 0;
    await click(generateAnglesBtn);
    const anglesMutatedPayload = calls.length ? calls[0].payload : null;

    // 3. Poses tab: default collapsed disclosure, pose selection + submit
    await click(findTab(container, "Poses"));
    const posesPanel = container.querySelector("#character-panel-poses");
    const posesToggle = posesPanel.querySelector(".advanced-section-toggle");
    const posesCollapsedByDefault =
      posesToggle?.getAttribute("aria-expanded") === "false" &&
      posesPanel.querySelector(".advanced-section-body") === null;

    const firstPoseThumb = posesPanel.querySelector(".pose-thumb");
    if (firstPoseThumb) {
      await click(firstPoseThumb);
    }
    await click(posesToggle);
    const posesExpandedControls = fieldControls(posesPanel);
    const controlScaleField = posesPanel.querySelector(".control-scale-field");
    const controlScaleStructure = controlScaleField
      ? {
          tagName: controlScaleField.tagName.toLowerCase(),
          hasWeightRow: Boolean(controlScaleField.querySelector(".lora-weight-row")),
          rowLabelTag:
            controlScaleField.querySelector(".lora-weight-row > :first-child")?.tagName?.toLowerCase() ?? null,
          rowLabelText: clean(controlScaleField.querySelector(".lora-weight-row > :first-child")?.textContent),
          valueText: clean(controlScaleField.querySelector(".lora-weight-value")?.textContent),
          hintText: clean(controlScaleField.querySelector("p.field-hint")?.textContent),
          hintInsideLabel: Boolean(controlScaleField.querySelector("label p.field-hint")),
          inputAriaLabel: controlScaleField.querySelector('input[type="range"]')?.getAttribute("aria-label") ?? null,
        }
      : null;
    calls.length = 0;
    const generatePoseBtn = findButton(posesPanel, /^Generate 1 pose/);
    if (generatePoseBtn && !generatePoseBtn.disabled) {
      await click(generatePoseBtn);
    }
    const posesPayload = calls.length ? calls[0].payload : null;
    let posesMutatedControlScale = null;
    const controlScaleInput = controlScaleField?.querySelector('input[type="range"]');
    if (controlScaleInput && generatePoseBtn && !generatePoseBtn.disabled) {
      await change(controlScaleInput, "1.15");
      calls.length = 0;
      await click(generatePoseBtn);
      posesMutatedControlScale = {
        valueText: clean(controlScaleField.querySelector(".lora-weight-value")?.textContent),
        submittedValue: calls.length ? (calls[0].payload?.advanced?.controlScale ?? null) : null,
      };
    }

    // 4. Test tab: controls + default & mutated characterTest submit
    await click(findTab(container, "Test"));
    const testPanel = container.querySelector("#character-panel-test");
    const testControls = fieldControls(testPanel);
    calls.length = 0;
    const testBtn = findButton(testPanel, /^Test Character$/);
    await click(testBtn);
    const testDefaultPayload = calls.length ? calls[0].payload : null;

    const countInput = [...testPanel.querySelectorAll('input[type="number"]')].find((node) =>
      clean(node.closest("label")?.textContent).startsWith("Count"),
    );
    if (countInput) {
      await change(countInput, "2");
    }
    calls.length = 0;
    await click(testBtn);
    const testMutatedPayload = calls.length ? calls[0].payload : null;

    return {
      id: surface.id,
      platform: surface.platform,
      model: surface.model,
      tabs: tabList,
      characterControls,
      characterMutations,
      anglesCollapsedByDefault,
      anglesExpandedControls,
      anglesDefaultPayload,
      anglesMutatedPayload,
      posesCollapsedByDefault,
      posesExpandedControls,
      controlScaleStructure,
      posesPayload,
      posesMutatedControlScale,
      testControls,
      testDefaultPayload,
      testMutatedPayload,
    };
  } finally {
    await close();
  }
}

async function withMountedComponent(renderElement, fn) {
  let identity = 0;
  const uuidSpy = vi
    .spyOn(crypto, "randomUUID")
    .mockImplementation(() => `00000000-0000-4000-8000-${String(++identity).padStart(12, "0")}`);
  const container = document.createElement("div");
  document.body.appendChild(container);
  const root = createRoot(container);
  try {
    await act(async () => {
      root.render(renderElement());
    });
    return await fn(container);
  } finally {
    await act(async () => {
      root.unmount();
    });
    container.remove();
    uuidSpy.mockRestore();
  }
}

export async function captureStructuredEditors() {
  const results = {};

  // 1. MultiPhaseEditor (phaseEditor)
  {
    let latestPhases = [];
    let latestEnabled = false;
    function PhaseHost() {
      const [enabled, setEnabled] = useState(false);
      const [phases, setPhases] = useState([{ steps: 4, guidance: 4.5, loras: [] }]);
      latestEnabled = enabled;
      latestPhases = phases;
      return (
        <MultiPhaseEditor
          enabled={enabled}
          onApplyTurboFinish={() => {
            setEnabled(true);
            setPhases([
              { steps: 4, guidance: 4.5, loras: [] },
              { steps: 4, guidance: 0, loras: [{ id: "krea_turbo", weight: 1.0 }] },
            ]);
          }}
          onChange={setPhases}
          onToggleEnabled={setEnabled}
          phases={phases}
          selectedLoras={[{ id: "krea_turbo", name: "Krea Turbo", role: "accelerator" }]}
        />
      );
    }
    results.phaseEditor = await withMountedComponent(() => <PhaseHost />, async (container) => {
      const initialControls = fieldControls(container);
      const enableBox = container.querySelector('.multiphase-enable input[type="checkbox"]');
      await click(enableBox);
      await click(findButton(container, /Add phase/));
      const stepsInputs = [...container.querySelectorAll('.multiphase-phase-fields input[type="number"]')];
      await change(stepsInputs[0], "6");
      const loraBox = container.querySelector('.multiphase-lora-row input[type="checkbox"]');
      await click(loraBox);
      return {
        initialControls,
        expandedControls: fieldControls(container),
        enabled: latestEnabled,
        phases: latestPhases,
      };
    });
  }

  // 2. PoseLibraryPicker (poseEditor)
  {
    let latestSelected = [];
    function PoseHost() {
      const [selectedIds, setSelectedIds] = useState([]);
      latestSelected = selectedIds;
      return (
        <PoseLibraryPicker
          categoryFilter
          loadUserPoses={async () => []}
          onClear={() => setSelectedIds([])}
          onToggle={(id) =>
            setSelectedIds((ids) => (ids.includes(id) ? ids.filter((v) => v !== id) : [...ids, id]))
          }
          selectedIds={selectedIds}
        />
      );
    }
    results.poseEditor = await withMountedComponent(() => <PoseHost />, async (container) => {
      await act(async () => {
        await new Promise((r) => setTimeout(r, 10));
      });
      const thumbButtons = [...container.querySelectorAll(".pose-thumb")];
      const thumbAriaLabels = thumbButtons.map((b) => b.getAttribute("aria-label"));
      if (thumbButtons[0]) await click(thumbButtons[0]);
      const selectedAfterFirst = [...latestSelected];
      const clearBtn = findButton(container, /^Clear$/);
      if (clearBtn) await click(clearBtn);
      return {
        thumbCount: thumbButtons.length,
        thumbAriaLabels,
        selectedAfterFirst,
        selectedAfterClear: [...latestSelected],
      };
    });
  }

  // 3. Flux3LayoutEditor (layoutEditor)
  {
    let latestLayout = null;
    const refs = [{ id: "ref_slot_1", label: "Studio Portrait", width: 1024, height: 1024 }];
    function LayoutHost() {
      const [value, setValue] = useState({ version: 1, boxes: [] });
      latestLayout = value;
      return <Flux3LayoutEditor height={1024} onChange={setValue} references={refs} value={value} width={1024} />;
    }
    results.layoutEditor = await withMountedComponent(() => <LayoutHost />, async (container) => {
      await click(findButton(container, /^Add placement box$/));
      const labelInput = container.querySelector('input[aria-label="Box label"]');
      await change(labelInput, "Hero lantern");
      const topInput = container.querySelector('input[aria-label="Target top"]');
      await change(topInput, "0.1");
      await click(findButton(container, /^Add source edit$/));
      return {
        controls: fieldControls(container),
        layout: latestLayout,
      };
    });
  }

  // 4. StructuredPromptBuilder (structuredPrompt / ideogramCaption)
  {
    let latestCaption = null;
    let latestMode = "form";
    function StructuredHost() {
      const [caption, setCaption] = useState(() => emptyCaption());
      const [mode, setMode] = useState("form");
      const [plainText, setPlainText] = useState("");
      latestCaption = caption;
      latestMode = mode;
      return (
        <StructuredPromptBuilder
          caption={caption}
          mode={mode}
          onCaptionChange={setCaption}
          onModeChange={setMode}
          onPlainTextChange={setPlainText}
          plainText={plainText}
          validation={validateCaption(caption)}
        />
      );
    }
    results.structuredPrompt = await withMountedComponent(() => <StructuredHost />, async (container) => {
      const highLevel = container.querySelector('input[placeholder*="One sentence"]');
      await change(highLevel, "Sunlit coastal studio");
      const styleToggle = container.querySelector('.structured-style legend input[type="checkbox"]');
      await click(styleToggle);
      const bg = container.querySelector("textarea.structured-textarea");
      await change(bg, "Weathered timber pier");
      await click(findButton(container, /^\+ Object$/));
      const elementDesc = [...container.querySelectorAll(".structured-element textarea")][0];
      await change(elementDesc, "Brass compass on wooden crate");
      await click(findButton(container, /^\+ Bounding box$/));
      const formControls = fieldControls(container);
      await click(findTab(container, "JSON"));
      const jsonArea = container.querySelector('textarea[aria-label="JSON caption"]');
      const jsonSnapshot = jsonArea?.value ?? "";
      return {
        mode: latestMode,
        formControls,
        caption: latestCaption,
        jsonRoundtripValid: jsonSnapshot.includes("Sunlit coastal studio"),
      };
    });
  }

  // 5. MossImageEditControls + MossTensorControls (mossImageEdit / mossTensor)
  {
    let latestOptions = null;
    let latestGen = null;
    let latestMossAdv = null;
    let latestPromptBatch = [];
    const mossModel = {
      id: "moss_image_base",
      conditionalComponents: [{ id: "edit", requiredFor: ["edit_image"] }],
      conditionalPurposes: { edit_image: { installState: "installed", blocked: false } },
    };
    const tensorAsset = {
      id: "tensor-pos-1",
      type: "tensor",
      displayName: "pos_emb.npy",
      tensor: { dtype: "float32", shape: [1, 77, 4096], byteLength: 1024, sha256: "a".repeat(64) },
    };
    function MossHost() {
      const [options, setOptions] = useState({ reference_max_edge: 1024, use_kv_cache: true });
      const [gen, setGen] = useState({ width: 1024, height: 1024, steps: 20, guidanceScale: 4, schedulerShift: 1, training_shift: 1, max_sequence_length: 512, negativePrompt: "" });
      const [mossAdv, setMossAdv] = useState(() => mossAdvancedDefaults());
      const [promptBatch, setPromptBatch] = useState([]);
      latestOptions = options;
      latestGen = gen;
      latestMossAdv = mossAdv;
      latestPromptBatch = promptBatch;
      return (
        <MossImageEditControls
          advanced={mossAdv}
          assets={[tensorAsset]}
          generation={gen}
          model={mossModel}
          onAdvancedChange={setMossAdv}
          onChange={setOptions}
          onGenerationChange={setGen}
          onPromptBatchChange={setPromptBatch}
          options={options}
          promptBatch={promptBatch}
          token="baseline-token"
        />
      );
    }
    results.mossImageEdit = await withMountedComponent(() => <MossHost />, async (container) => {
      const details = container.querySelector("details.moss-edit-advanced");
      const collapsedByDefault = Boolean(details && !details.open);
      await click(details.querySelector("summary"));
      const maxEdge = [...container.querySelectorAll('input[type="number"]')].find((node) =>
        clean(node.closest("label")?.textContent).startsWith("Reference maximum edge"),
      );
      await change(maxEdge, "768");
      const kvBox = [...container.querySelectorAll('input[type="checkbox"]')].find((node) =>
        clean(node.closest("label")?.textContent).includes("Cache reference K/V"),
      );
      await click(kvBox);
      const outputSelect = [...container.querySelectorAll("select")].find((node) =>
        clean(node.closest("label")?.textContent).startsWith("Native output"),
      );
      await change(outputSelect, "latents");
      const batchBox = [...container.querySelectorAll('input[type="checkbox"]')].find((node) =>
        clean(node.closest("label")?.textContent).includes("Native text prompt batch"),
      );
      await click(batchBox);
      const batchArea = container.querySelector('textarea[aria-label="One positive prompt per conditioning row"]');
      await change(batchArea, "Row one\nRow two");
      return {
        collapsedByDefault,
        expandedControls: fieldControls(container),
        options: latestOptions,
        generation: latestGen,
        mossAdvanced: latestMossAdv,
        promptBatch: latestPromptBatch,
      };
    });
  }

  // 6. BatchPromptPanel (promptBatch)
  {
    let latestState = null;
    function BatchHost() {
      const [promptsText, setPromptsText] = useState("{{subject}} at dawn\n{{subject}} at dusk");
      const [tagsText, setTagsText] = useState("study, lighting");
      const [variableValues, setVariableValues] = useState({ subject: ["lighthouse", "harbor"] });
      const [name, setName] = useState("Coastal Study");
      const [scope, setScope] = useState("project");
      latestState = { promptsText, tagsText, variableValues, name, scope };
      return (
        <BatchPromptPanel
          batches={[]}
          count={2}
          name={name}
          onDelete={() => {}}
          onImport={(payload) => {
            setName(payload.name ?? "");
            setPromptsText((payload.prompts ?? []).join("\n"));
          }}
          onLoad={() => {}}
          onNameChange={setName}
          onPromptsTextChange={setPromptsText}
          onSave={() => {}}
          onScopeChange={setScope}
          onTagsTextChange={setTagsText}
          onVariableValuesChange={setVariableValues}
          projectId="baseline-project"
          promptsText={promptsText}
          scope={scope}
          tagsText={tagsText}
          variableValues={variableValues}
        />
      );
    }
    results.promptBatch = await withMountedComponent(() => <BatchHost />, async (container) => {
      const imported = fromPromptBatchImport(
        JSON.stringify({
          schemaVersion: 1,
          name: "Imported Batch",
          prompts: ["{{hero}} portrait"],
          variables: [{ key: "hero", values: ["astronaut"] }],
        }),
      );
      return {
        controls: fieldControls(container),
        totalText: clean(container.querySelector(".batch-total")?.textContent),
        previewText: clean(container.querySelector(".batch-preview-text")?.textContent),
        state: latestState,
        importedPreview: { name: imported.name, prompts: imported.prompts },
      };
    });
  }

  // 7. WorkflowDropPanel (sampleIndex)
  {
    const shareData = {
      schemaVersion: 1,
      mode: "edit_image",
      model: "moss_image_base",
      prompt: "Studio relight",
      width: 1024,
      height: 1024,
      count: 3,
      seed: 42,
      producer: { name: "SceneWorks", version: "0.11.1" },
    };
    const advKey = "advanced";
    shareData[advKey] = {
      mossImageAdvanced: { output: "images" },
      mossImageSampleIndex: 2,
    };
    const offer = {
      share: shareData,
      report: {
        model: { state: "resolved", name: "MOSS Image Base", id: "moss_image_base" },
        inputs: [],
        loras: [],
        settings: [],
      },
    };
    results.sampleIndex = await withMountedComponent(
      () => (
        <WorkflowDropPanel
          assets={[]}
          canImport
          importState={{ busy: false, done: false, error: "" }}
          offer={offer}
          onDismiss={() => {}}
          onImport={() => {}}
          onUse={() => {}}
        />
      ),
      async () => {
        const modal = document.body.querySelector(".workflow-drop-modal");
        const notes = [...(modal?.querySelectorAll(".workflow-drop-note") ?? [])].map((n) => clean(n.textContent));
        const actions = [...(modal?.querySelectorAll(".workflow-drop-actions button") ?? [])].map((b) => ({
          label: clean(b.textContent),
          disabled: b.disabled,
        }));
        return { notes, actions };
      },
    );
  }

  // 8. ControlPanel (<AdvancedSection> + poseEditor + controlScale)
  {
    const events = [];
    function ControlHost() {
      const [mode, setMode] = useState("pose");
      const [poseIds, setPoseIds] = useState([]);
      const [passthrough, setPassthrough] = useState(false);
      const [scale, setScale] = useState(0.9);
      return (
        <ControlPanel
          characters={[]}
          controlImageAssetId=""
          controlImageAssets={[]}
          controlImagePassthrough={passthrough}
          controlMode={mode}
          controlScale={scale}
          controlScaleConfig={{ label: "Control strength", default: 0.9, min: 0, max: 2, step: 0.05 }}
          loadUserPoses={async () => []}
          onClearPoses={() => setPoseIds([])}
          onControlImageChange={() => {}}
          onControlImagePassthroughChange={(v) => {
            events.push({ kind: "passthrough", value: v });
            setPassthrough(v);
          }}
          onControlModeChange={(m) => {
            events.push({ kind: "mode", value: m });
            setMode(m);
          }}
          onControlScaleChange={(s) => {
            events.push({ kind: "scale", value: s });
            setScale(s);
          }}
          onTogglePose={(id) => {
            events.push({ kind: "togglePose", id });
            setPoseIds((ids) => (ids.includes(id) ? ids.filter((v) => v !== id) : [...ids, id]));
          }}
          projectId="baseline-project"
          selectedPoseIds={poseIds}
          supportedModes={["pose", "canny", "depth"]}
        />
      );
    }
    results.controlPanel = await withMountedComponent(() => <ControlHost />, async (container) => {
      const toggle = container.querySelector(".control-panel .advanced-section-toggle");
      const collapsedByDefault =
        toggle?.getAttribute("aria-expanded") === "false" &&
        container.querySelector(".control-mode-tabs") === null;
      await click(toggle);
      await act(async () => {
        await new Promise((r) => setTimeout(r, 10));
      });
      const firstPose = container.querySelector(".pose-thumb");
      if (firstPose) await click(firstPose);
      const cannyTab = findTab(container, "Canny");
      await click(cannyTab);
      const passBox = container.querySelector('.control-image-section input[type="checkbox"]');
      await click(passBox);
      const slider = container.querySelector('.control-scale input[type="range"]');
      await change(slider, "1.25");
      return {
        collapsedByDefault,
        expandedControls: fieldControls(container),
        events,
      };
    });
  }

  // 9. IrisRestoreControls (irisRestore)
  {
    let latestIris = null;
    function IrisHost() {
      const [value, setValue] = useState({ scale: 4, inputSizing: "budgeted", colorFix: true });
      latestIris = value;
      return <IrisRestoreControls idPrefix="pat8-iris" models={[]} onChange={setValue} planBody={null} value={value} />;
    }
    results.irisRestore = await withMountedComponent(() => <IrisHost />, async (container) => {
      const initialControls = fieldControls(container);
      await click(findButton(container, /^2×$/));
      const colorBox = container.querySelector('input[type="checkbox"]');
      await click(colorBox);
      return {
        initialControls,
        valueAfterMutations: latestIris,
      };
    });
  }

  // 10. FilmRenderOptions
  {
    let latestRegime = "recommended_turbo";
    const baseDraft = {
      id: "film-1",
      revision: 1,
      renderRegime: "recommended_turbo",
      productionPlan: {
        model: { id: "wan_2_2", tier: "high", resolution: "1280x720", loras: [] },
        shots: [{ id: "shot-1", resolution: "1280x720", conditioning: { mode: "text_to_video" } }],
      },
      referencePack: { references: [] },
    };
    function FilmHost() {
      const [draft, setDraft] = useState(baseDraft);
      latestRegime = draft.renderRegime;
      return (
        <FilmRenderOptions
          disabled={false}
          draft={draft}
          onChange={(mutator) => {
            setDraft((prev) => {
              const next = structuredClone(prev);
              mutator(next);
              return next;
            });
          }}
          projectId="baseline-project"
          token="baseline-token"
        />
      );
    }
    results.filmRenderOptions = await withMountedComponent(() => <FilmHost />, async (container) => {
      await act(async () => {
        await new Promise((r) => setTimeout(r, 20));
      });
      const initialControls = fieldControls(container);
      const qualityRadio = [...container.querySelectorAll('input[type="radio"]')].find((node) =>
        clean(node.closest("label")?.textContent).startsWith("Full quality"),
      );
      if (qualityRadio) await click(qualityRadio);
      return {
        initialControls,
        selectedRegime: latestRegime,
        effectiveText: clean(container.querySelector(".ve-film-render-effective")?.textContent),
      };
    });
  }

  // 11. PresetAdvancedSection + PresetManagerScreen disclosure
  {
    const updates = [];
    function PresetHost() {
      const [form, setForm] = useState({
        negativePrompt: "blurry",
        steps: "20",
        guidanceScale: "5",
        sampler: "euler",
        scheduler: "simple",
        schedulerShift: "1.5",
        order: "2",
      });
      return (
        <PresetAdvancedSection
          activeSegment={{ workflow: "text_to_image" }}
          editable
          form={form}
          samplerMenu={["euler", "dpmpp_2m"]}
          schedulerMenu={["simple", "normal"]}
          updateField={(key, val) => {
            updates.push({ key, val });
            setForm((prev) => ({ ...prev, [key]: val }));
          }}
        />
      );
    }
    const sectionSnapshot = await withMountedComponent(() => <PresetHost />, async (container) => {
      const initialControls = fieldControls(container);
      const stepsInput = [...container.querySelectorAll('input[type="number"]')].find((node) =>
        clean(node.closest("label")?.textContent).startsWith("Steps"),
      );
      await change(stepsInput, "32");
      const orderInput = [...container.querySelectorAll('input[type="number"]')].find((node) =>
        clean(node.closest("label")?.textContent).startsWith("Sort order"),
      );
      await change(orderInput, "5");
      return { initialControls, updates };
    });

    const catalog = currentCandidate();
    const zModel = installedModel(
      catalog.models.find((m) => m.id === "z_image_turbo"),
      "linux",
    );
    const screenSnapshot = await withMountedComponent(
      () => (
        <AppContext.Provider
          value={{
            activeProject: { id: "baseline-project", name: "Baseline Project" },
            presets: [],
            imageModels: [zModel],
            videoModels: [],
            models: [zModel],
            loras: [],
            macCapabilities: catalog.platforms.linux,
            createPreset: vi.fn(async () => ({ id: "p-1" })),
            updatePreset: vi.fn(async () => ({})),
            deletePreset: vi.fn(async () => ({})),
            setActiveView: vi.fn(),
          }}
        >
          <PresetManagerScreen />
        </AppContext.Provider>
      ),
      async (container) => {
        const newBtn = findButton(container, /New preset/i);
        if (newBtn) await click(newBtn);
        const toggle = container.querySelector(".preset-form-section .advanced-section-toggle");
        const advancedSection = toggle?.closest(".preset-form-section");
        const collapsedByDefault =
          toggle?.getAttribute("aria-expanded") === "false" &&
          (advancedSection?.querySelector(".advanced-section-body") ?? null) === null;
        if (toggle) await click(toggle);
        const expandedAfterClick = toggle?.getAttribute("aria-expanded") === "true";
        const expandedBody = advancedSection?.querySelector(".advanced-section-body");
        const expandedFieldLabels = expandedBody ? fieldControls(expandedBody).map((c) => c.label) : [];
        return { collapsedByDefault, expandedAfterClick, expandedFieldLabels };
      },
    );

    results.presetAdvanced = {
      ...sectionSnapshot,
      managerDisclosure: screenSnapshot,
    };
  }

  return results;
}
