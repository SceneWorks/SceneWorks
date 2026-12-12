import React, { act } from "react";
import workerReport from "../../training/irisDatasetReport.fixture.json";
import { createRoot } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { setInput } from "../../testUtils/dom.js";
import trainingTargets from "../../../../../tests/fixtures/rust_migration_contracts/training/target-registry.json";

import {
  configDraftFromTarget,
  configValidation,
  trainingConfigSnapshot,
  trainingTargetLicense,
} from "../../training/trainingConfig.js";
import { irisDepthTarget, irisJob, irisRestoreTarget, irisTarget } from "../../training/iris.testSupport.js";
import { summarize } from "../../validation/issues.js";
import { ConfigureJobPanel } from "./ConfigureJobPanel.jsx";

// The highest-stakes glue in sc-6534: the Train button must disable when the readiness gate is
// Blocked, and stay enabled otherwise. A wrong binding either blocks a trainable set or trains an
// untrainable one — neither is caught by the pure-helper or store tests. ConfigureJobPanel is
// presentational, so a minimal fixture (advanced/network/adapter sections off) mounts it cheaply.
//
// sc-10647 moved the panel onto the app-wide validation core: one `configValidity` summary now
// gates the button, tones the pill, fills the chip row, and outlines the broken inputs. The tests
// below drive it through the real `configValidation` rules rather than hand-built summaries, so a
// rule whose kind or field is wrong fails here rather than passing on a fixture that agrees with it.

let container;
let root;

beforeEach(() => {
  global.IS_REACT_ACT_ENVIRONMENT = true;
  container = document.createElement("div");
  document.body.appendChild(container);
  root = createRoot(container);
});

afterEach(async () => {
  await act(async () => root.unmount());
  container.remove();
});

function mount(node) {
  act(() => root.render(node));
}

it("exposes FLUX.3 source options inside the existing advanced training form", () => {
  const selectedTarget = trainingTargets.targets.find((target) => target.id === "flux3_klein_edit_lora");
  mount(<ConfigureJobPanel {...baseProps({ selectedTarget, showAdvancedConfig: true, configDraft: { ...VALID_DRAFT, flux3: '{"mode":"edit","caption_dropout":0.25}' } })} />);
  expect(container.textContent).toContain("Source options");
  const source = Array.from(container.querySelectorAll("textarea")).find((input) => input.value.includes("caption_dropout"));
  expect(source.title).toBe(selectedTarget.ui.description);
  expect(source.title).toContain("exactly one reference");
  expect(source.closest("label").textContent).toContain("Source options (JSON)");
});

it.each(["flux3_klein_lora", "flux3_klein_edit_lora"])("renders native choices and submits selected values for %s", (id) => {
  const selectedTarget = trainingTargets.targets.find((target) => target.id === id);
  const activeDataset = { id: "ds_flux3", name: "Synthetic fixtures" };
  let draft = configDraftFromTarget(selectedTarget, activeDataset, ["auto"]);
  mount(<ConfigureJobPanel {...baseProps({ selectedTarget, activeDataset, showAdvancedConfig: true, configDraft: draft, updateConfigDraft: (key, value) => { draft = { ...draft, [key]: value }; } })} />);
  const menu = (name) => Array.from(container.querySelectorAll("label")).find((label) => label.textContent.trim().startsWith(name)).querySelector("select");
  const values = (select) => Array.from(select.options, (option) => option.value);
  const timestep = menu("Timestep type");
  expect(values(timestep)).toEqual(["uniform", "linear", "sigmoid", "logit_normal", "mode", "cosmap", "sigma_sqrt"]);
  expect(values(timestep)).not.toContain("weighted");
  expect(values(menu("Timestep bias"))).toEqual(["balanced"]);
  expect(menu("Timestep bias").disabled).toBe(true);
  expect(values(menu("Loss type"))).toEqual(["mse"]);
  expect(menu("Loss type").disabled).toBe(true);
  const precision = menu("Precision");
  expect(precision).not.toBeNull();
  expect(values(precision)).toEqual(["bf16", "f32"]);
  for (const choice of values(precision)) {
    act(() => { precision.value = choice; precision.dispatchEvent(new window.Event("change", { bubbles: true })); });
    expect(trainingConfigSnapshot({ activeDataset, configDraft: draft, selectedTarget }).config.advanced.mixedPrecision).toBe(choice);
  }
  for (const choice of values(timestep)) {
    act(() => { timestep.value = choice; timestep.dispatchEvent(new window.Event("change", { bubbles: true })); });
    const body = trainingConfigSnapshot({ activeDataset, configDraft: draft, selectedTarget });
    expect(body.config.advanced.timestepType).toBe(choice);
    expect(body.config.advanced.timestepBias).toBe("balanced");
    expect(body.config.advanced.lossType).toBe("mse");
    expect(body.config.advanced.flux3.mode).toBe(id.includes("edit") ? "edit" : "captioned");
  }
});

const noop = () => {};

// A draft that satisfies every rule, so a test can break exactly one thing.
const VALID_DRAFT = {
  outputName: "out",
  triggerWord: "trg",
  optimizer: "adamw",
  rank: 16,
  alpha: 16,
  learningRate: 0.0001,
  steps: 1000,
  resolution: 1024,
  batchSize: 1,
  gradientAccumulation: 1,
  saveEvery: 250,
  seed: 42,
};

const TARGET = { id: "t1", name: "Target One", baseModel: "base" };
const DATASET = { id: "ds1", name: "Set" };

// Run the real rules. `configValidity` is never hand-assembled: a fixture that agreed with a
// broken rule set would make these tests vacuous.
function validityFor(draft = VALID_DRAFT, ctx = { activeDataset: DATASET, selectedTarget: TARGET }) {
  return summarize(configValidation(draft, ctx));
}

function outerBaseProps(overrides = {}) {
  return baseProps(overrides);
}

function baseProps(overrides = {}) {
  return {
    active: { id: "configure", title: "Configure training job" },
    setActiveView: noop,
    configValidity: validityFor(),
    trainingTargetsError: "",
    trainingPresetsError: "",
    configError: "",
    configMessage: "",
    selectedTarget: { id: "t1", name: "Target One", baseModel: "base" },
    setSelectedTargetId: noop,
    trainingTargets: [{ id: "t1", name: "Target One" }],
    macTargetBlocked: () => false,
    updateSelectedPreset: noop,
    selectedPreset: null,
    targetPresets: [],
    openDataset: noop,
    activeDataset: { id: "ds1", name: "Set" },
    datasets: [{ id: "ds1", name: "Set" }],
    updateConfigDraft: noop,
    configDraft: VALID_DRAFT,
    outputScopes: [],
    qualityTiers: [],
    updateQualityTier: noop,
    gpuOptions: ["auto"],
    showAdvancedConfig: false,
    setShowAdvancedConfig: noop,
    showNetworkType: false,
    networkTypeOptions: [],
    macLokrOnWanBlocked: false,
    isLokrNetwork: false,
    visibleOptimizerOptions: [],
    visibleLrSchedulerOptions: [],
    showTrainingAdapter: false,
    visibleTrainingAdapterVersions: [],
    visibleResolutionOptions: [],
    submittingJob: false,
    resetConfigDefaults: noop,
    submitTrainingJob: noop,
    configSnapshot: null,
    // sc-8942 (F-140): the Dataset Doctor readout props are now one grouped `datasetDoctor`
    // bundle (report/loading + the six fix-action handlers) shared with DatasetEditorPanel.
    datasetDoctor: { report: null, loading: false },
    ...overrides,
  };
}

it("renders a target-seeded logit-normal timestep schedule", () => {
  const selectedTarget = {
    ...TARGET,
    kernel: "sd3_lora",
    defaults: {
      ...VALID_DRAFT,
      advanced: { timestepType: "logit_normal" },
    },
  };
  const configDraft = configDraftFromTarget(selectedTarget, DATASET, ["auto"]);

  mount(
    <ConfigureJobPanel
      {...baseProps({ selectedTarget, configDraft, showAdvancedConfig: true })}
    />,
  );

  const timestepSelect = [...container.querySelectorAll("label")]
    .find((label) => label.textContent.includes("Timestep type"))
    ?.querySelector("select");
  expect(timestepSelect?.value).toBe("logit_normal");
  expect([...timestepSelect.options].map((option) => option.textContent)).toContain("Logit Normal");
});

it.each([
  ["Anima", "anima_lora"],
])("does not offer SD3-only logit-normal scheduling for %s", (_name, kernel) => {
  const selectedTarget = {
    ...TARGET,
    kernel,
    defaults: {
      ...VALID_DRAFT,
      advanced: { timestepType: "sigmoid" },
    },
  };
  const configDraft = configDraftFromTarget(selectedTarget, DATASET, ["auto"]);

  mount(
    <ConfigureJobPanel
      {...baseProps({ selectedTarget, configDraft, showAdvancedConfig: true })}
    />,
  );

  const timestepSelect = [...container.querySelectorAll("label")]
    .find((label) => label.textContent.includes("Timestep type"))
    ?.querySelector("select");
  const values = [...timestepSelect.options].map((option) => option.value);
  expect(values).toEqual(["sigmoid", "linear", "uniform", "weighted"]);
  expect(values).not.toContain("logit_normal");
});

function submitButton() {
  return container.querySelector(".training-config-actions button.primary-action");
}

function chips() {
  return [...container.querySelectorAll(".validation-chip")].map((chip) => chip.textContent);
}

describe("ConfigureJobPanel readiness gate", () => {
  it("enables Train when the config is ready and readiness does not block", () => {
    mount(<ConfigureJobPanel {...baseProps()} />);
    const button = submitButton();
    expect(button.textContent).toContain("training");
    expect(button.disabled).toBe(false);
  });

  // Readiness is no longer a separate prop (sc-10648): a Blocked gate is one of
  // configValidity's errors, so it disables Train and shows up in the chip row like any
  // other. Drive it through the real rules via ctx.datasetNotReady.
  it("disables Train and names the reason when the dataset readiness gate is Blocked", () => {
    const configValidity = validityFor(VALID_DRAFT, {
      activeDataset: DATASET,
      selectedTarget: TARGET,
      datasetNotReady: true,
    });
    mount(
      <ConfigureJobPanel
        {...baseProps({
          configValidity,
          datasetDoctor: {
            report: { gate: "blocked", subScores: { technical: 0 }, counts: { fatal: 1 }, itemCount: 2, items: [], datasetFlags: [] },
            loading: false,
          },
        })}
      />,
    );
    expect(submitButton().disabled).toBe(true);
    expect(chips()).toContain("This dataset isn’t ready to train yet — open Data Sets to add or fix images.");
  });

  it("keeps Train disabled when the config itself is not ready", () => {
    const configValidity = validityFor(VALID_DRAFT, { activeDataset: null, selectedTarget: TARGET });
    mount(<ConfigureJobPanel {...baseProps({ configValidity })} />);
    expect(submitButton().disabled).toBe(true);
  });
});

// The bidirectional pair the epic's testing contract demands (epic 10644). A test that only
// asserts the happy path passes against a broken implementation — that is exactly how sc-10492
// shipped green. Each of these must fail if the requirement/error split is collapsed either way.
describe("ConfigureJobPanel surfaces broken values and stays quiet about unfilled ones", () => {
  it("chips a cleared number and outlines the input it names", () => {
    const configValidity = validityFor({ ...VALID_DRAFT, rank: "" });
    mount(<ConfigureJobPanel {...baseProps({ configValidity, configDraft: { ...VALID_DRAFT, rank: "" }, showAdvancedConfig: true })} />);

    expect(chips()).toContain("Rank must be greater than zero");
    expect(submitButton().disabled).toBe(true);

    // R5: the chip names Rank, so the Rank box must show it. Twenty-five inputs sit in this form.
    const rank = [...container.querySelectorAll("label")].find((label) => label.textContent.startsWith("Rank"));
    expect(rank.querySelector("input").getAttribute("aria-invalid")).toBe("true");
  });

  // Direction 1: flip `error` → `requirement` and the chip must vanish. Driving the real rules
  // means this fails the moment a numeric rule is mis-kinded.
  it("says nothing about a field the user simply has not filled in", () => {
    const configValidity = validityFor(
      { ...VALID_DRAFT, outputName: "", triggerWord: "" },
      { activeDataset: null, selectedTarget: TARGET },
    );
    mount(<ConfigureJobPanel {...baseProps({ configValidity, configDraft: { ...VALID_DRAFT, outputName: "", triggerWord: "" } })} />);

    // Three requirements are live — dataset, LoRA name, trigger phrase — and none of them speaks.
    expect(container.querySelector(".validation-chips")).toBeNull();
    expect(chips()).toEqual([]);
    // ...yet Start is dead, and the pill is the only thing that says so.
    expect(submitButton().disabled).toBe(true);
    expect(container.querySelector(".ready-pill").textContent).toBe("Needs input");
  });

  // Direction 2: widen the filter to every issue and the requirement hints leak back in. Pinning
  // the exact chip set is what catches that — a `toContain` assertion would not.
  it("shows the broken value without the unfilled-field hints beside it", () => {
    const draft = { ...VALID_DRAFT, outputName: "", rank: "" };
    const configValidity = validityFor(draft, { activeDataset: null, selectedTarget: TARGET });
    mount(<ConfigureJobPanel {...baseProps({ configValidity, configDraft: draft, showAdvancedConfig: true })} />);

    // Pinned exactly. "Select a saved dataset" also exists as the Dataset select's own
    // placeholder <option>, so an assertion over the whole page's text would be answering a
    // different question — scope it to the chip row.
    expect(chips()).toEqual(["Rank must be greater than zero"]);
    expect(container.querySelector(".validation-chips").textContent).not.toContain("Select a saved dataset");
    expect(container.querySelector(".validation-chips").textContent).not.toContain("Name the");
  });

  it("leaves an unfilled field unoutlined, so a fresh form is not red", () => {
    const draft = { ...VALID_DRAFT, outputName: "" };
    const configValidity = validityFor(draft, { activeDataset: DATASET, selectedTarget: TARGET });
    mount(<ConfigureJobPanel {...baseProps({ configValidity, configDraft: draft })} />);

    const name = [...container.querySelectorAll("label")].find((label) => label.textContent.startsWith("LoRA name"));
    expect(name.querySelector("input").getAttribute("aria-invalid")).toBeNull();
    expect(container.querySelector("[aria-invalid]")).toBeNull();
  });

  // sc-15036: a full base fine-tune produces a MODEL, not an adapter. Two things must follow it
  // through the panel, or the Studio describes a run it is not making: the name field must say
  // "base checkpoint", and the Output scope PICKER must be replaced by an explanation (the model
  // catalog has one global user manifest — a "project" scope it cannot honour would be a control
  // that silently does nothing, the sc-14056 gradient-checkpointing precedent).
  //
  // Discriminating: the SAME props, one field flipped.
  it("names a full base fine-tune's output field and replaces the scope picker", () => {
    const labelStarting = (text) =>
      [...container.querySelectorAll("label")].find((label) => label.textContent.startsWith(text));

    const adapterProps = baseProps({
      outputScopes: ["project", "global"],
      configDraft: { ...VALID_DRAFT, networkType: "lora" },
      isFullFinetune: false,
    });
    mount(<ConfigureJobPanel {...adapterProps} />);
    expect(labelStarting("LoRA name")).toBeTruthy();
    expect(labelStarting("Base checkpoint name")).toBeFalsy();
    expect(labelStarting("Output scope").querySelector("select")).toBeTruthy();

    mount(
      <ConfigureJobPanel
        {...baseProps({
          outputScopes: ["project", "global"],
          configDraft: { ...VALID_DRAFT, networkType: "full" },
          isFullFinetune: true,
        })}
      />,
    );
    expect(labelStarting("Base checkpoint name")).toBeTruthy();
    expect(labelStarting("LoRA name")).toBeFalsy();
    const scope = labelStarting("Output scope");
    expect(scope.querySelector("select")).toBeNull();
    expect(scope.textContent).toContain("global model library");
  });

  it("tones the pill Ready when the draft is whole", () => {
    mount(<ConfigureJobPanel {...baseProps()} />);
    const pill = container.querySelector(".ready-pill");
    expect(pill.textContent).toBe("Ready");
    expect(pill.className).toContain("is-ready");
  });
});

// sc-10689: configValidation raises a `> 0` error for eight numeric fields; every one must
// name an input the user can reach, or the chip points at a control that isn't on the screen
// and Start dies unfixably (the epic's own defect class, one step worse). This drove the bug:
// batchSize and gradientAccumulation were validated with no input, so clearing either chipped
// with nothing to outline. The map is the field label configValidation uses, which is also the
// panel's label text — so it double-checks the two agree.
describe("every validated numeric field maps to a reachable, outline-able input", () => {
  const FIELD_LABELS = {
    rank: "Rank",
    alpha: "Alpha",
    learningRate: "Learning rate",
    steps: "Steps",
    resolution: "Resolution",
    batchSize: "Batch size",
    gradientAccumulation: "Gradient accumulation",
    saveEvery: "Checkpoint cadence",
  };

  for (const [field, label] of Object.entries(FIELD_LABELS)) {
    it(`chips ${field} and outlines the ${label} control the chip names`, () => {
      const draft = { ...VALID_DRAFT, [field]: "" };
      const configValidity = validityFor(draft);
      mount(
        <ConfigureJobPanel
          {...baseProps({ configValidity, configDraft: draft, showAdvancedConfig: true, visibleResolutionOptions: [512, 768, 1024] })}
        />,
      );

      expect(chips()).toContain(`${label} must be greater than zero`);

      const control = [...container.querySelectorAll("label")]
        .find((node) => node.textContent.trim().startsWith(label))
        ?.querySelector("input, select");
      expect(control).toBeTruthy();
      expect(control.getAttribute("aria-invalid")).toBe("true");
    });
  }
});

// sc-14056 — the full base fine-tune. Gradient (activation) checkpointing has no full-tune
// implementation yet (sc-14989) and the engine hard-errors on `full_finetune + gradient_checkpointing`
// rather than ignoring the flag, so the worker clears it for a full run. If the panel kept offering a
// checked box, the user would tick a control that is then silently dropped — the exact silence the
// engine refuses. Assert the swap in BOTH directions so this cannot pass by hiding the box always.
describe("ConfigureJobPanel full base fine-tune", () => {
  function checkpointingCheckbox() {
    return [...container.querySelectorAll(".training-advanced-toggles label")].find((node) =>
      node.textContent.includes("Gradient checkpointing"),
    );
  }

  it("offers the gradient-checkpointing toggle on an adapter run", () => {
    mount(<ConfigureJobPanel {...baseProps({ showAdvancedConfig: true, isFullFinetune: false })} />);
    expect(checkpointingCheckbox()).toBeTruthy();
    expect(container.textContent).not.toContain("not available for a full base fine-tune");
  });

  it("replaces it with an explanation on a full base fine-tune", () => {
    mount(
      <ConfigureJobPanel
        {...baseProps({
          showAdvancedConfig: true,
          isFullFinetune: true,
          selectedTarget: {
            ...TARGET,
            defaults: {
              advanced: {
                fullFinetuneConfig: {
                  mixedPrecision: "f32",
                  gradientCheckpointing: false,
                },
              },
            },
          },
          configDraft: { ...VALID_DRAFT, precision: "bf16" },
        })}
      />,
    );
    expect(checkpointingCheckbox()).toBeFalsy();
    expect(container.textContent).toContain(
      "Gradient checkpointing is not available for a full base fine-tune yet",
    );
    const precision = [...container.querySelectorAll("label")]
      .find((node) => node.textContent.trim().startsWith("Precision"))
      ?.querySelector("input");
    expect(precision).toBeTruthy();
    expect(precision.disabled).toBe(true);
    expect(precision.value).toBe("f32");
    expect(container.textContent).toContain("requires F32 for full base fine-tuning");
  });

  it("preserves MLX full-finetune precision and checkpointing controls", () => {
    mount(
      <ConfigureJobPanel
        {...baseProps({
          showAdvancedConfig: true,
          isFullFinetune: true,
          configDraft: { ...VALID_DRAFT, precision: "bf16", gradientCheckpointing: true },
        })}
      />,
    );
    const precision = [...container.querySelectorAll("label")]
      .find((node) => node.textContent.trim().startsWith("Precision"))
      ?.querySelector("input");
    expect(precision.disabled).toBe(false);
    expect(precision.value).toBe("bf16");
    expect(checkpointingCheckbox()).toBeTruthy();
    expect(checkpointingCheckbox().querySelector("input").checked).toBe(true);
  });

  // Mage advertises all three of its trainer paths. Each must render a HUMAN label, not the raw
  // token — an option falling through `networkTypeLabel`'s `?? value` shows "lokr"/"full" verbatim,
  // which is how you can tell a label was never added.
  it("offers all three Mage network types with human labels", () => {
    mount(
      <ConfigureJobPanel
        {...baseProps({
          showAdvancedConfig: true,
          showNetworkType: true,
          networkTypeOptions: ["lora", "lokr", "full"],
          configDraft: { ...VALID_DRAFT, networkType: "full" },
          isFullFinetune: true,
        })}
      />,
    );
    const select = [...container.querySelectorAll("label")]
      .find((node) => node.textContent.trim().startsWith("Network type"))
      ?.querySelector("select");
    expect(select).toBeTruthy();
    const options = [...select.querySelectorAll("option")].map((option) => option.textContent.trim());
    expect(options).toEqual(["LoRA", "LoKr (LyCORIS Kronecker)", "Full base fine-tune"]);
    expect(options).not.toContain("lokr");
    expect(options).not.toContain("full");
  });

  // LoKr is an ADAPTER path, so it must keep the gradient-checkpointing control that the full path
  // replaces — the swap keys off the full-tune flag, not merely off "not lora".
  it("keeps the gradient-checkpointing toggle on a LoKr run", () => {
    mount(
      <ConfigureJobPanel
        {...baseProps({
          showAdvancedConfig: true,
          showNetworkType: true,
          networkTypeOptions: ["lora", "lokr", "full"],
          configDraft: { ...VALID_DRAFT, networkType: "lokr" },
          isLokrNetwork: true,
          isFullFinetune: false,
        })}
      />,
    );
    expect(checkpointingCheckbox()).toBeTruthy();
    // …and the LoKr factor field appears, which is the control LoKr actually needs.
    const factor = [...container.querySelectorAll("label")].find((node) =>
      node.textContent.trim().startsWith("LoKr factor"),
    );
    expect(factor).toBeTruthy();
  });
});

// ControlNet preprocessor provisioning. The panel must both SHOW the offer and have the run
// blocked; those are two different wires (the notice prop vs the validation context), and getting
// only one right is the failure this covers — an offer beside a live Start button, or a dead Start
// button with nothing on screen explaining it.
describe("ConfigureJobPanel — missing control preprocessor", () => {
  const CONTROL_TARGET = {
    id: "krea_pose_control",
    name: "Krea Pose Control",
    outputKind: "control_branch",
    defaults: { advanced: { controlType: "pose" } },
  };
  const DWPOSE = {
    id: "dwpose_pose_detector",
    name: "DWPose Pose Detector",
    installState: "missing",
    downloadSizeLabel: "330 MB",
  };

  it("offers the download and blocks Start training", () => {
    const missingControlModels = [DWPOSE];
    mount(
      <ConfigureJobPanel
        {...baseProps({
          selectedTarget: CONTROL_TARGET,
          missingControlModels,
          // The real rules, with the same list the notice renders — so the button and the offer
          // cannot disagree.
          configValidity: validityFor(VALID_DRAFT, {
            activeDataset: DATASET,
            selectedTarget: CONTROL_TARGET,
            missingControlModels,
          }),
          onDownloadModel: noop,
        })}
      />,
    );
    expect(container.querySelector(".required-models-notice")).toBeTruthy();
    expect(container.textContent).toContain("DWPose Pose Detector");
    expect(container.textContent).toContain("Pose ControlNet training");
    const start = [...container.querySelectorAll("button")].find((el) =>
      el.textContent.includes("Start training"),
    );
    expect(start).toBeTruthy();
    expect(start.disabled).toBe(true);
  });

  it("renders no notice for a provisioned ControlNet run", () => {
    mount(
      <ConfigureJobPanel
        {...baseProps({
          selectedTarget: CONTROL_TARGET,
          missingControlModels: [],
          configValidity: validityFor(VALID_DRAFT, {
            activeDataset: DATASET,
            selectedTarget: CONTROL_TARGET,
            missingControlModels: [],
          }),
        })}
      />,
    );
    expect(container.querySelector(".required-models-notice")).toBeNull();
  });

  // A LoRA target renders no condition at all, so it must never see this.
  it("renders no notice for a LoRA target", () => {
    mount(<ConfigureJobPanel {...baseProps({ missingControlModels: [] })} />);
    expect(container.querySelector(".required-models-notice")).toBeNull();
  });
});

// sc-25685/sc-25686: the Iris-3B target. Every control maps to an option the trainer accepts, and a
// control the trainer ignores or refuses is not offered.
describe("ConfigureJobPanel — Iris", () => {
  const IRIS_DATASET = { id: "ds1", name: "Set", items: [{ id: "i1", captions: { short: "a", tags: "b" } }] };

  function irisProps(overrides = {}, draftOverrides = {}, irisOverrides = {}) {
    const selectedTarget = irisTarget();
    const seeded = configDraftFromTarget(selectedTarget, IRIS_DATASET, ["auto"], "trg");
    const configDraft = { ...seeded, ...draftOverrides, iris: { ...seeded.iris, ...irisOverrides } };
    return baseProps({
      selectedTarget,
      configDraft,
      activeDataset: IRIS_DATASET,
      showAdvancedConfig: true,
      showNetworkType: true,
      networkTypeOptions: ["lora", "lokr", "full"],
      visibleOptimizerOptions: ["adamw", "muon"],
      visibleLrSchedulerOptions: ["constant", "cosine"],
      visibleResolutionOptions: [256, 512, 1024],
      configValidity: summarize(configValidation(configDraft, { activeDataset: IRIS_DATASET, selectedTarget })),
      irisContext: {
        previousRuns: [irisJob({ id: "job_a", outputName: "Run A" })],
        fullRuns: [],
        captionFieldOptions: ["caption", "short", "tags"],
        trainingLane: "mlx",
        dataWalk: null,
      },
      ...overrides,
    });
  }

  const labelled = (text, selector = "select") =>
    [...container.querySelectorAll("label")].find((label) => label.textContent.startsWith(text))?.querySelector(selector);
  const optionValues = (select) => [...select.options].map((option) => option.value);

  it("renders the collapsed Iris section for iris_train only", () => {
    mount(<ConfigureJobPanel {...irisProps()} />);
    const section = container.querySelector("details.training-iris-options");
    expect(section).not.toBeNull();
    expect(section.open).toBe(false);

    act(() => root.render(<ConfigureJobPanel {...baseProps({ showAdvancedConfig: true })} />));
    expect(container.querySelector("details.training-iris-options")).toBeNull();
  });

  it("hides gradient checkpointing and says why", () => {
    mount(<ConfigureJobPanel {...irisProps()} />);
    expect(container.textContent).not.toMatch(/^Gradient checkpointing$/m);
    const checkbox = [...container.querySelectorAll("label.training-checkbox-field")].find((label) =>
      label.textContent.includes("Gradient checkpointing"),
    );
    expect(checkbox).toBeUndefined();
    expect(container.textContent).toContain("does not implement gradient checkpointing");
  });

  it("keeps the gradient checkpointing checkbox for a legacy target", () => {
    mount(<ConfigureJobPanel {...baseProps({ showAdvancedConfig: true })} />);
    const checkbox = [...container.querySelectorAll("label.training-checkbox-field")].find((label) =>
      label.textContent.includes("Gradient checkpointing"),
    );
    expect(checkbox).toBeDefined();
  });

  it("offers exactly the advertised schedules, bias, loss and precisions", () => {
    mount(<ConfigureJobPanel {...irisProps()} />);
    expect(optionValues(labelled("Timestep type"))).toEqual(["logit_normal", "uniform"]);
    const bias = labelled("Timestep bias");
    expect(optionValues(bias)).toEqual(["balanced"]);
    expect(bias.disabled).toBe(true);
    const loss = labelled("Loss type");
    expect(optionValues(loss)).toEqual(["mse"]);
    expect(loss.disabled).toBe(true);
    expect(optionValues(labelled("Precision"))).toEqual(["bf16", "f32"]);
  });

  it("keeps the legacy menus and free-text precision for a target that advertises none", () => {
    mount(<ConfigureJobPanel {...baseProps({ showAdvancedConfig: true })} />);
    expect(optionValues(labelled("Timestep bias"))).toEqual(["balanced", "high_noise", "low_noise"]);
    expect(labelled("Timestep bias").disabled).toBe(false);
    expect(optionValues(labelled("Loss type"))).toEqual(["mse", "mae"]);
    expect(labelled("Precision", "input")).toBeTruthy();
    expect(labelled("Precision", "select")).toBeFalsy();
  });

  it("shows the muon extras only under muon and init only for a full run", () => {
    mount(<ConfigureJobPanel {...irisProps()} />);
    expect(labelled("Muon momentum", "input")).toBeFalsy();
    expect(labelled("Initialization")).toBeFalsy();
    act(() => root.render(<ConfigureJobPanel {...irisProps({}, { optimizer: "muon", networkType: "full" })} />));
    expect(labelled("Muon momentum", "input")).toBeTruthy();
    expect(labelled("Muon Nesterov")).toBeTruthy();
    expect(optionValues(labelled("Initialization"))).toEqual(["weights", "random"]);
    expect(labelled("Start from a previous full run's weights")).toBeTruthy();
  });

  it("offers the dataset's caption fields and the previous Iris runs", () => {
    mount(<ConfigureJobPanel {...irisProps()} />);
    expect(optionValues(labelled("Caption field"))).toEqual(["caption", "short", "tags"]);
    expect(optionValues(labelled("Resume a previous run"))).toEqual(["", "job_a"]);
    // Resume knobs are only offered once a run is picked.
    expect(labelled("Data policy")).toBeFalsy();
    act(() => root.render(<ConfigureJobPanel {...irisProps({}, { resumeFromJobId: "job_a" })} />));
    expect(optionValues(labelled("Data policy"))).toEqual(["", "exact", "new_phase"]);
  });

  it("disables the sample prompts while Iris' upstream prompts are on", () => {
    mount(<ConfigureJobPanel {...irisProps({}, {}, { upstream_validation_prompts: true })} />);
    expect(container.querySelector(".training-sample-prompts textarea").disabled).toBe(true);
    expect(container.textContent).toContain("seven built-in validation prompts replace these");
  });

  it("shows the declared memory floor for the active lane", () => {
    mount(<ConfigureJobPanel {...irisProps()} />);
    const hint = container.querySelector('[aria-label="Memory floor"]');
    expect(hint.textContent).toContain("16 GiB");
    expect(hint.textContent).toContain("16 GiB (declared, not yet measured)");
    expect(hint.textContent).not.toContain("24 GiB");
  });

  it("renders the data-walk warning when the preflight returns one", () => {
    const warning = "Only 640 of 700 items will be used: Iris walks whole 640-item chunks.";
    mount(<ConfigureJobPanel {...irisProps({ irisContext: { dataWalk: { applies: true, warning } } })} />);
    expect(container.querySelector(".inline-warning[role=status]")?.textContent).toBe(warning);
    // Non-blocking: the run is still startable.
    expect(submitButton().disabled).toBe(false);
  });

  it("outlines a typed portable micro-step refusal on the authored field", () => {
    mount(<ConfigureJobPanel
      {...irisProps({}, { gradientAccumulation: "4", sampleEvery: "250", saveEvery: "200" })}
      trainingRefusal={{ code: "invalid_training_option", field: "config.advanced.sampleEvery", detail: "Sample cadence must match accumulation" }}
    />);
    expect(labelled("Sample cadence", "input").getAttribute("aria-invalid")).toBe("true");
    expect(labelled("Checkpoint cadence", "input").getAttribute("aria-invalid")).toBeNull();
    expect(chips()).toContain("Sample cadence must match accumulation");
    expect(submitButton().disabled).toBe(true);
  });
});

describe("Iris depth / restoration (sc-25687 / sc-25688)", () => {
  // A label's own text (its direct text nodes), not its control's options.
  const labels = () =>
    [...container.querySelectorAll("label")].map((label) =>
      [...label.childNodes].filter((node) => node.nodeType === 3).map((node) => node.textContent).join("").trim(),
    );
  const mountTask = (selectedTarget, extra = {}) => {
    const configDraft = { ...configDraftFromTarget(selectedTarget, DATASET, ["auto"]), outputName: "out" };
    const configValidity = summarize(configValidation(configDraft, { activeDataset: DATASET, selectedTarget }));
    mount(
      <ConfigureJobPanel
        {...baseProps({ selectedTarget, configDraft, configValidity, showAdvancedConfig: true, isFullFinetune: configDraft.networkType === "full", ...extra })}
      />,
    );
    return configValidity;
  };

  const checkpointingToggle = () =>
    [...container.querySelectorAll("label.training-checkbox-field")].find((label) => label.textContent.includes("Gradient checkpointing"));

  it("offers gradient checkpointing for a task on a lane that implements it, with the full_ac floor", () => {
    mountTask(irisDepthTarget(), { irisContext: { trainingLane: "candle" } });
    expect(checkpointingToggle()).toBeDefined();
    expect(container.querySelector('[aria-label="Gradient checkpointing availability"]')).toBeNull();
    expect(container.querySelector('[aria-label="Memory floor"]').textContent).toContain("84 GiB (extrapolated");
    // Toggle on: the hint reads the lane's full_ac row, as the gate does.
    const selectedTarget = irisDepthTarget();
    const configDraft = { ...configDraftFromTarget(selectedTarget, DATASET, ["auto"]), outputName: "out", gradientCheckpointing: true };
    act(() =>
      root.render(
        <ConfigureJobPanel
          {...baseProps({ selectedTarget, configDraft, showAdvancedConfig: true, isFullFinetune: true, irisContext: { trainingLane: "candle" } })}
        />,
      ),
    );
    expect(container.querySelector('[aria-label="Memory floor"]').textContent).toContain("68 GiB (extrapolated");
  });

  it("explains where gradient checkpointing is implemented on a lane that lacks it", () => {
    const selectedTarget = irisDepthTarget();
    const configDraft = { ...configDraftFromTarget(selectedTarget, DATASET, ["auto"]), outputName: "out", gradientCheckpointing: true };
    mount(
      <ConfigureJobPanel
        {...baseProps({ selectedTarget, configDraft, showAdvancedConfig: true, isFullFinetune: true, irisContext: { trainingLane: "mlx" } })}
      />,
    );
    expect(checkpointingToggle()).toBeUndefined();
    const why = container.querySelector('[aria-label="Gradient checkpointing availability"]');
    expect(why.textContent).toContain("implemented on Candle/CUDA (GPU memory)");
    expect(container.textContent).not.toContain("does not implement gradient checkpointing");
    // A stale toggle never moves the floor on a lane that would refuse it.
    expect(container.querySelector('[aria-label="Memory floor"]').textContent).toContain("80 GiB (declared");
  });

  it("hides the prompt/sampler controls, shows the start, size and invalid-example policy, and is ready", () => {
    const validity = mountTask(irisDepthTarget(), { irisContext: { checkDataset: async () => ({}) } });
    expect(validity.ready).toBe(true);
    const shown = labels();
    for (const hidden of ["Trigger phrase", "Sample count", "Sample steps", "Timestep type", "Guidance scale", "Rank", "Resolution"]) {
      expect(shown).not.toContain(hidden);
    }
    expect(container.querySelector(".training-sample-prompts textarea")).toBeNull();
    expect(shown).toEqual(expect.arrayContaining(["Start from", "Training size height", "Invalid examples"]));
    expect([...container.querySelectorAll("button")].map((button) => button.textContent)).toContain("Check dataset");
    expect(container.textContent).toContain("Base checkpoint name");
  });

  it("states the full fine-tune's floor up front and offers LoRA as an explicit switch", () => {
    const calls = [];
    mountTask(irisRestoreTarget(), {
      networkTypeOptions: ["full", "lora", "lokr"],
      updateConfigDraft: (key, value) => calls.push([key, value]),
      irisContext: { trainingLane: "mlx" },
    });
    expect(container.querySelector('[aria-label="Memory floor"]').textContent).toContain("128 GiB");
    const offer = container.querySelector('[aria-label="Lighter restoration option"]');
    expect(offer.textContent).toContain("56 GiB");
    expect(calls).toEqual([]);
    act(() => [...offer.querySelectorAll("button")].find((button) => button.textContent === "Use LoRA instead").click());
    expect(calls).toEqual([["networkType", "lora"]]);
  });

  it("keeps rank for a restoration adapter and reports the dataset check", async () => {
    // The worker's real report shape (a worker test compares this fixture with a real report).
    const report = workerReport;
    mountTask(irisRestoreTarget(), { irisContext: { checkDataset: async () => report } });
    expect(labels()).not.toContain("Rank");
    expect(labels()).toContain("Resolution");
    const check = [...container.querySelectorAll("button")].find((button) => button.textContent === "Check dataset");
    await act(async () => check.click());
    const status = container.querySelector('[aria-label="Dataset check"]');
    expect(status.textContent).toContain("Blocked");
    expect(status.textContent).toContain("1 trainable · 0 invalid · 1 unreadable");
    expect(status.textContent).toContain(`b: ${workerReport.items[1].reason}`);

    const lora = { ...configDraftFromTarget(irisRestoreTarget(), DATASET, ["auto"]), outputName: "out", networkType: "lora" };
    mount(<ConfigureJobPanel {...baseProps({ selectedTarget: irisRestoreTarget(), configDraft: lora, showAdvancedConfig: true })} />);
    expect(labels()).toContain("Rank");
  });
});

// sc-24826 (epic 2123): weight noising is an off-by-default advanced toggle, offered only for a
// target whose platform trainer declares it (`limits.supportsWeightNoise`, from the targets
// endpoint). Checking it seeds the upstream-suggested sigma into the draft (which
// `trainingConfigSnapshot` carries to the job); unchecking clears it; the toggle is checked only
// for a positive sigma; the sigma input exists while the draft holds a value.
describe("ConfigureJobPanel weight noise", () => {
  const Z_IMAGE = {
    id: "z_image_turbo_lora",
    name: "Z-Image-Turbo LoRA",
    baseModel: "z_image_turbo",
    limits: { supportsWeightNoise: true },
  };
  const SDXL = { id: "sdxl_lora", name: "SDXL LoRA", baseModel: "sdxl", limits: { networkTypes: ["lora", "lokr"] } };

  function toggle() {
    return [...container.querySelectorAll(".training-advanced-toggles label")]
      .find((node) => node.textContent.includes("Weight noise"))
      ?.querySelector("input[type=checkbox]");
  }
  function sigmaInput() {
    return [...container.querySelectorAll("label")]
      .find((node) => node.textContent.trim().startsWith("Weight noise sigma"))
      ?.querySelector("input");
  }
  function mountWith({ target = Z_IMAGE, draft = VALID_DRAFT, calls = [] } = {}) {
    mount(
      <ConfigureJobPanel
        {...baseProps({
          showAdvancedConfig: true,
          selectedTarget: target,
          configDraft: draft,
          configValidity: validityFor(draft, { activeDataset: DATASET, selectedTarget: target }),
          updateConfigDraft: (field, value) => calls.push([field, value]),
        })}
      />,
    );
    return calls;
  }

  it("is off by default and seeds 0.0125 when enabled", () => {
    const calls = mountWith();
    expect(toggle()).toBeTruthy();
    expect(toggle().checked).toBe(false);
    expect(sigmaInput()).toBeUndefined();
    act(() => toggle().click());
    expect(calls).toEqual([["weightNoiseSigma", "0.0125"]]);
  });

  it("offers no toggle for a target that does not support weight noise (SDXL)", () => {
    mountWith({ target: SDXL });
    expect(container.textContent).toContain("Gradient checkpointing");
    expect(toggle()).toBeUndefined();
    expect(sigmaInput()).toBeUndefined();
  });

  it("shows the sigma input while enabled and clears the draft when disabled", () => {
    const calls = mountWith({ draft: { ...VALID_DRAFT, weightNoiseSigma: "0.0125" } });
    expect(toggle().checked).toBe(true);
    expect(sigmaInput().value).toBe("0.0125");
    expect(sigmaInput().getAttribute("max")).toBe("0.1");
    act(() => toggle().click());
    expect(calls).toEqual([["weightNoiseSigma", ""]]);
  });

  it("reads a zero sigma as off", () => {
    mountWith({ draft: { ...VALID_DRAFT, weightNoiseSigma: "0" } });
    expect(toggle().checked).toBe(false);
  });

  it("outlines an above-limit sigma", () => {
    mountWith({ draft: { ...VALID_DRAFT, weightNoiseSigma: "0.5" } });
    expect(sigmaInput().getAttribute("aria-invalid")).toBe("true");
  });

  // sc-24827: a "0" draft is off, but the input stays mounted so a user typing "0.02" through "0"
  // never loses the field; re-checking seeds the suggestion.
  it("keeps the sigma input mounted for a zero draft and re-seeds on check", () => {
    const calls = mountWith({ draft: { ...VALID_DRAFT, weightNoiseSigma: "0" } });
    expect(sigmaInput().value).toBe("0");
    act(() => toggle().click());
    expect(calls).toEqual([["weightNoiseSigma", "0.0125"]]);
  });
});

// sc-24827 (epic 2123): annealed gradient noise is an off-by-default advanced toggle, offered only
// for a target whose trainer declares it (`limits.supportsGradientNoise`). Checking it seeds the
// upstream eta (0.01) and gamma (0.55); unchecking clears both; the eta/gamma inputs exist while the
// eta draft holds a value, carry the API maxima, and are outlined when invalid.
describe("ConfigureJobPanel gradient noise", () => {
  const SUPPORTING = {
    id: "z_image_turbo_lora",
    name: "Z-Image-Turbo LoRA",
    baseModel: "z_image_turbo",
    limits: { supportsWeightNoise: true, supportsGradientNoise: true },
  };
  const WEIGHT_ONLY = { ...SUPPORTING, limits: { supportsWeightNoise: true } };
  const CONTROL = {
    id: "krea_pose_control",
    name: "Krea Pose Control",
    outputKind: "control_branch",
    defaults: { advanced: { controlType: "pose" } },
    limits: {},
  };

  function toggle(label) {
    return [...container.querySelectorAll(".training-advanced-toggles label")]
      .find((node) => node.textContent.trim() === label)
      ?.querySelector("input[type=checkbox]");
  }
  function input(label) {
    return [...container.querySelectorAll("label")]
      .find((node) => node.textContent.trim().startsWith(label))
      ?.querySelector("input");
  }
  function mountWith({ target = SUPPORTING, draft = VALID_DRAFT, calls = [] } = {}) {
    mount(
      <ConfigureJobPanel
        {...baseProps({
          showAdvancedConfig: true,
          selectedTarget: target,
          configDraft: draft,
          configValidity: validityFor(draft, { activeDataset: DATASET, selectedTarget: target }),
          updateConfigDraft: (field, value) => calls.push([field, value]),
        })}
      />,
    );
    return calls;
  }

  it("is off by default and seeds eta 0.01 + gamma 0.55 when enabled", () => {
    const calls = mountWith();
    expect(toggle("Gradient noise")).toBeTruthy();
    expect(toggle("Gradient noise").checked).toBe(false);
    expect(input("Gradient noise eta")).toBeUndefined();
    expect(input("Gradient noise gamma")).toBeUndefined();
    act(() => toggle("Gradient noise").click());
    expect(calls).toEqual([
      ["gradientNoiseEta", "0.01"],
      ["gradientNoiseGamma", "0.55"],
    ]);
  });

  it("shows eta/gamma with the API maxima while enabled and clears both when disabled", () => {
    const calls = mountWith({ draft: { ...VALID_DRAFT, gradientNoiseEta: "0.01", gradientNoiseGamma: "0.55" } });
    expect(toggle("Gradient noise").checked).toBe(true);
    expect(input("Gradient noise eta").value).toBe("0.01");
    expect(input("Gradient noise eta").getAttribute("max")).toBe("0.1");
    expect(input("Gradient noise gamma").value).toBe("0.55");
    expect(input("Gradient noise gamma").getAttribute("max")).toBe("1");
    act(() => toggle("Gradient noise").click());
    expect(calls).toEqual([
      ["gradientNoiseEta", ""],
      ["gradientNoiseGamma", ""],
    ]);
  });

  it("reads a zero eta as off", () => {
    mountWith({ draft: { ...VALID_DRAFT, gradientNoiseEta: "0" } });
    expect(toggle("Gradient noise").checked).toBe(false);
    expect(input("Gradient noise eta").value).toBe("0");
  });

  it("outlines an above-limit eta and gamma", () => {
    mountWith({ draft: { ...VALID_DRAFT, gradientNoiseEta: "0.5", gradientNoiseGamma: "3" } });
    expect(input("Gradient noise eta").getAttribute("aria-invalid")).toBe("true");
    expect(input("Gradient noise gamma").getAttribute("aria-invalid")).toBe("true");
  });

  it("gates each toggle on its own flag", () => {
    mountWith({ target: WEIGHT_ONLY });
    expect(toggle("Weight noise")).toBeTruthy();
    expect(toggle("Gradient noise")).toBeUndefined();
  });

  it("offers neither toggle (nor their inputs) on the control-branch target", () => {
    mountWith({
      target: CONTROL,
      draft: { ...VALID_DRAFT, weightNoiseSigma: "0.0125", gradientNoiseEta: "0.01" },
    });
    expect(toggle("Weight noise")).toBeUndefined();
    expect(toggle("Gradient noise")).toBeUndefined();
    expect(input("Weight noise sigma")).toBeUndefined();
    expect(input("Gradient noise eta")).toBeUndefined();
  });
});

// sc-2127 (epic 2123): multi-resolution buckets are an off-by-default advanced toggle. Checking it
// seeds rows from the target's resolutions; the row editor edits/adds/removes rows through the draft
// and is outlined when the list is invalid.
describe("ConfigureJobPanel resolution buckets", () => {
  const bucketTarget = { ...TARGET, limits: { resolutions: [512, 768, 1024], supportsResolutionBuckets: true } };
  function toggle() {
    return [...container.querySelectorAll(".training-advanced-toggles label")]
      .find((node) => node.textContent.includes("Multi-resolution buckets"))
      ?.querySelector("input[type=checkbox]");
  }
  const editor = () => container.querySelector(".training-resolution-buckets");
  const rows = (...pairs) => pairs.map(([resolution, repeats]) => ({ resolution: String(resolution), repeats: String(repeats) }));

  it("is off by default and seeds the target's resolutions when enabled", () => {
    const calls = [];
    const draft = { ...VALID_DRAFT, resolution: "768" };
    mount(
      <ConfigureJobPanel
        {...baseProps({
          showAdvancedConfig: true,
          selectedTarget: bucketTarget,
          configDraft: draft,
          updateConfigDraft: (field, value) => calls.push([field, value]),
        })}
      />,
    );
    expect(toggle().checked).toBe(false);
    expect(editor()).toBeNull();
    act(() => toggle().click());
    expect(calls).toEqual([["resolutionBuckets", rows([512, 1], [768, 1])]]);
  });

  it("edits, adds and removes rows, and clears the list when disabled", () => {
    const calls = [];
    const draft = { ...VALID_DRAFT, resolutionBuckets: rows([512, 16], [1024, 1]) };
    mount(
      <ConfigureJobPanel
        {...baseProps({
          showAdvancedConfig: true,
          selectedTarget: bucketTarget,
          configDraft: draft,
          configValidity: validityFor(draft, { activeDataset: DATASET, selectedTarget: bucketTarget }),
          updateConfigDraft: (field, value) => calls.push([field, value]),
        })}
      />,
    );
    expect(toggle().checked).toBe(true);
    expect(editor().getAttribute("aria-invalid")).toBeNull();
    const rectangleToggle = [...editor().querySelectorAll("button")].find(
      (button) => button.textContent === "Use width × height buckets",
    );
    expect(rectangleToggle.disabled).toBe(true);
    act(() => rectangleToggle.click());
    expect(calls).toEqual([]);
    const repeats = container.querySelector('[aria-label="Bucket 1 repeats"]');
    expect(repeats.value).toBe("16");
    expect(repeats.getAttribute("max")).toBe("100");
    const resolution = container.querySelector('[aria-label="Bucket 2 resolution"]');
    expect([...resolution.options].map((option) => option.value)).toEqual(["512", "768", "1024"]);
    act(() => {
      resolution.value = "768";
      resolution.dispatchEvent(new Event("change", { bubbles: true }));
    });
    act(() => container.querySelector('[aria-label="Remove bucket 1"]').click());
    act(() => [...editor().querySelectorAll("button")].find((node) => node.textContent === "Add bucket").click());
    act(() => toggle().click());
    expect(calls).toEqual([
      ["resolutionBuckets", rows([512, 16], [768, 1])],
      ["resolutionBuckets", rows([1024, 1])],
      ["resolutionBuckets", [...rows([512, 16], [1024, 1]), { resolution: String(VALID_DRAFT.resolution), repeats: "1" }]],
      ["resolutionBuckets", null],
    ]);
  });

  it("edits literal MOSS seed zero and randomizes a concrete draft exactly once", () => {
    const calls = [];
    const moss = { ...bucketTarget, kernel: "moss_image_lora" };
    const random = vi.spyOn(Math, "random").mockReturnValue(0.25);
    try {
      mount(<ConfigureJobPanel {...baseProps({
        showAdvancedConfig: true, selectedTarget: moss, configDraft: VALID_DRAFT,
        updateConfigDraft: (field, value) => calls.push([field, value]),
      })} />);
      const seed = container.querySelector('[aria-label="MOSS training seed"]');
      expect(seed.value).toBe("42");
      expect(seed.getAttribute("min")).toBe("0");
      expect(seed.getAttribute("max")).toBeNull();
      const randomize = container.querySelector('[title="Randomize seed"]');
      expect(randomize.getAttribute("aria-label")).toBe("Randomize seed");
      expect(randomize.closest("label")).toBeNull();
      random.mockClear();
      act(() => randomize.click());
      expect(random).toHaveBeenCalledTimes(1);
      expect(calls).toEqual([["seed", "250000000"]]);
      act(() => setInput(seed, "0"));
      expect(calls[1]).toEqual(["seed", "0"]);
    } finally {
      random.mockRestore();
    }
  });

  it("lets MOSS users independently change both frozen-encoder cache controls", () => {
    const calls = [];
    const moss = { ...bucketTarget, kernel: "moss_image_lora" };
    mount(
      <ConfigureJobPanel
        {...baseProps({
          showAdvancedConfig: true,
          selectedTarget: moss,
          configDraft: { ...VALID_DRAFT, cacheLatents: false, cacheTextEmbeddings: true },
          updateConfigDraft: (field, value) => calls.push([field, value]),
        })}
      />,
    );
    const cache = (text) => [...container.querySelectorAll("label")]
      .find((label) => label.textContent.trim() === text).querySelector("input");
    const latents = cache("Cache VAE latents");
    const embeddings = cache("Cache text embeddings");
    expect(latents.disabled).toBe(false);
    expect(embeddings.disabled).toBe(false);
    expect(latents.checked).toBe(false);
    expect(embeddings.checked).toBe(true);
    act(() => latents.click());
    act(() => embeddings.click());
    expect(calls).toEqual([["cacheLatents", true], ["cacheTextEmbeddings", false]]);
  });

  it("seeds and edits true MOSS rectangles without inventing module aliases", () => {
    const calls = [];
    const moss = { ...bucketTarget, id: "moss_image_base_lora", kernel: "moss_image_lora" };
    const draft = {
      ...VALID_DRAFT,
      loraTargetModules: "q\nlayers.0.proj.ffn_up_gate",
      resolutionBuckets: [{ width: "768", height: "1024", repeats: "1" }],
    };
    mount(
      <ConfigureJobPanel
        {...baseProps({
          showAdvancedConfig: true,
          selectedTarget: moss,
          configDraft: draft,
          configValidity: validityFor(draft, { activeDataset: DATASET, selectedTarget: moss }),
          updateConfigDraft: (field, value) => calls.push([field, value]),
        })}
      />,
    );
    expect(container.querySelector('[aria-label="MOSS target modules"]').value).toBe("q\nlayers.0.proj.ffn_up_gate");
    const width = container.querySelector('[aria-label="Bucket 1 width"]');
    const height = container.querySelector('[aria-label="Bucket 1 height"]');
    expect(width.value).toBe("768");
    expect(height.value).toBe("1024");
    act(() => setInput(width, "1024"));
    act(() => setInput(height, "768"));
    act(() => [...editor().querySelectorAll("button")].find((button) => button.textContent === "Use square buckets").click());
    act(() => toggle().click());
    expect(calls).toEqual([
      ["resolutionBuckets", [{ width: "1024", height: "1024", repeats: "1" }]],
      ["resolutionBuckets", [{ width: "768", height: "768", repeats: "1" }]],
      ["resolutionBuckets", [{ resolution: "768", repeats: "1" }]],
      ["resolutionBuckets", null],
    ]);

    const seedCalls = [];
    mount(
      <ConfigureJobPanel
        {...baseProps({
          showAdvancedConfig: true,
          selectedTarget: moss,
          configDraft: { ...VALID_DRAFT, resolution: "768" },
          updateConfigDraft: (field, value) => seedCalls.push([field, value]),
        })}
      />,
    );
    act(() => toggle().click());
    expect(seedCalls).toEqual([["resolutionBuckets", [
      { resolution: "512", repeats: "1" },
      { resolution: "768", repeats: "1" },
    ]]]);
  });

  it("serializes the enabled MOSS toggle as the native legacy multi-resolution defaults", () => {
    const moss = { ...bucketTarget, kernel: "moss_image_lora", limits: { ...bucketTarget.limits, resolutions: [256, 512, 768, 1024] } };
    let current = { ...VALID_DRAFT };
    mount(<ConfigureJobPanel {...baseProps({
      showAdvancedConfig: true, selectedTarget: moss, configDraft: current,
      updateConfigDraft: (key, value) => { current = { ...current, [key]: value }; },
    })} />);
    act(() => toggle().click());
    const expected = [{ resolution: 256, repeats: 1 }, { resolution: 512, repeats: 1 }, { resolution: 768, repeats: 1 }, { resolution: 1024, repeats: 1 }];
    const snapshot = trainingConfigSnapshot({ activeDataset: DATASET, configDraft: current, selectedTarget: moss });
    expect(snapshot.config.advanced.resolutionBuckets).toEqual(expected);
    const restored = configDraftFromTarget({ ...moss, defaults: snapshot.config }, DATASET, ["auto"]);
    expect(trainingConfigSnapshot({ activeDataset: DATASET, configDraft: restored, selectedTarget: moss }).config.advanced.resolutionBuckets).toEqual(expected);
    // Explicit conversion remains available without mixing row shapes.
    mount(<ConfigureJobPanel {...baseProps({ showAdvancedConfig: true, selectedTarget: moss, configDraft: current,
      updateConfigDraft: (key, value) => { current = { ...current, [key]: value }; },
    })} />);
    expect(container.textContent).toContain("equal-aspect ties use the first row");
    act(() => [...editor().querySelectorAll("button")].find((button) => button.textContent === "Use width × height buckets").click());
    expect(current.resolutionBuckets).toEqual(expected.map(({ resolution, repeats }) => ({ width: String(resolution), height: String(resolution), repeats: String(repeats) })));
    expect(configValidation(current, { activeDataset: DATASET, selectedTarget: moss }).filter((entry) => entry.field === "resolutionBuckets")).toEqual([]);
  });

  it.each(["width", "height"])("preserves incremental %s edits and exposes malformed or fractional text without truncation", (field) => {
    const moss = { ...bucketTarget, kernel: "moss_image_lora" };
    let current = { ...VALID_DRAFT, resolutionBuckets: [{ width: "768", height: "1024", repeats: "1" }] };
    const render = () => mount(<ConfigureJobPanel {...baseProps({
      showAdvancedConfig: true,
      selectedTarget: moss,
      configDraft: current,
      configValidity: validityFor(current, { activeDataset: DATASET, selectedTarget: moss }),
      updateConfigDraft: (key, value) => { current = { ...current, [key]: value }; },
    })} />);
    render();
    const other = field === "width" ? "height" : "width";
    const unchanged = current.resolutionBuckets[0][other];
    for (const value of ["", "5", "51", "512", "768x1024x512", "768.0000000000000001", "1024"]) {
      act(() => setInput(container.querySelector(`[aria-label="Bucket 1 ${field}"]`), value));
      render();
      expect(container.querySelector(`[aria-label="Bucket 1 ${field}"]`).value).toBe(value);
      expect(current.resolutionBuckets[0][field]).toBe(value);
      expect(current.resolutionBuckets[0][other]).toBe(unchanged);
      const valid = ["512", "1024"].includes(value);
      expect(editor().getAttribute("aria-invalid")).toBe(valid ? null : "true");
      expect(container.querySelector(".training-config-actions .primary-action").disabled).toBe(!valid);
      if (!valid) expect(container.textContent).toMatch(new RegExp(`Bucket 1: ${field}.*whole`, "i"));
    }
  });

  it("keeps fractional repeat draft text visible and blocks training rather than rounding it", () => {
    const moss = { ...bucketTarget, kernel: "moss_image_lora" };
    let current = { ...VALID_DRAFT, resolutionBuckets: [{ width: "768", height: "1024", repeats: "1" }] };
    const render = () => mount(<ConfigureJobPanel {...baseProps({
      showAdvancedConfig: true, selectedTarget: moss, configDraft: current,
      configValidity: validityFor(current, { activeDataset: DATASET, selectedTarget: moss }),
      updateConfigDraft: (key, value) => { current = { ...current, [key]: value }; },
    })} />);
    render();
    act(() => setInput(container.querySelector('[aria-label="Bucket 1 repeats"]'), "1.0000000000000001"));
    render();
    expect(container.querySelector('[aria-label="Bucket 1 repeats"]').value).toBe("1.0000000000000001");
    expect(editor().getAttribute("aria-invalid")).toBe("true");
    expect(container.textContent).toContain("Bucket 1: repeats must be a whole number from 1 to 100");
    expect(container.querySelector(".training-config-actions .primary-action").disabled).toBe(true);
    expect(trainingConfigSnapshot({ activeDataset: DATASET, configDraft: current, selectedTarget: moss }).config.advanced.resolutionBuckets[0].repeats).toBeNull();
  });

  it("offers no toggle for a target whose trainer does not declare buckets (LTX-2.5)", () => {
    const ltx25 = { ...TARGET, id: "ltx_2_5_video_lora", baseModel: "ltx_2_5", ui: { subjectRestrictedNormalLoss: false }, limits: { resolutions: [512, 768, 1024] } };
    mount(
      <ConfigureJobPanel
        {...baseProps({
          showAdvancedConfig: true,
          selectedTarget: ltx25,
          configValidity: validityFor(VALID_DRAFT, { activeDataset: DATASET, selectedTarget: ltx25 }),
        })}
      />,
    );
    expect(container.textContent).toContain("Gradient checkpointing");
    expect(toggle()).toBeUndefined();
    expect(editor()).toBeNull();
  });

  it("outlines a list with a non-positive repeat", () => {
    const draft = { ...VALID_DRAFT, resolutionBuckets: rows([512, 0]) };
    mount(
      <ConfigureJobPanel
        {...baseProps({
          showAdvancedConfig: true,
          selectedTarget: bucketTarget,
          configDraft: draft,
          configValidity: validityFor(draft, { activeDataset: DATASET, selectedTarget: bucketTarget }),
        })}
      />,
    );
    expect(editor().getAttribute("aria-invalid")).toBe("true");
  });
});

// sc-2125 (epic 2123): depth anchoring is an off-by-default advanced toggle, offered only for a
// target whose platform trainer declares it (`limits.supportsDepthAnchoring`, the same mechanism as
// weight noise). Checking it seeds the upstream DA2-Small weight; its knobs only exist while it is
// on, and an invalid knob is outlined.
describe("ConfigureJobPanel depth anchoring", () => {
  const Z_IMAGE = {
    id: "z_image_turbo_lora",
    name: "Z-Image-Turbo LoRA",
    baseModel: "z_image_turbo",
    limits: { supportsDepthAnchoring: true },
  };
  const SDXL = { id: "sdxl_lora", name: "SDXL LoRA", baseModel: "sdxl", limits: { networkTypes: ["lora", "lokr"] } };

  function toggle() {
    return [...container.querySelectorAll(".training-advanced-toggles label")]
      .find((node) => node.textContent.includes("Depth anchoring"))
      ?.querySelector("input[type=checkbox]");
  }
  function field(label) {
    return [...container.querySelectorAll("label")]
      .find((node) => node.textContent.trim().startsWith(label))
      ?.querySelector("input, select");
  }
  function mountWith({ target = Z_IMAGE, draft = VALID_DRAFT, calls = [] } = {}) {
    mount(
      <ConfigureJobPanel
        {...baseProps({
          showAdvancedConfig: true,
          selectedTarget: target,
          configDraft: draft,
          configValidity: validityFor(draft, { activeDataset: DATASET, selectedTarget: target }),
          updateConfigDraft: (name, value) => calls.push([name, value]),
        })}
      />,
    );
    return calls;
  }

  // Epic 2123 review: the help text names the target's own x0 decoder (`limits.x0Decoder`), not
  // TAEF1 for every family. Mutation: restore the hard-coded TAEF1 tooltip ⇒ red.
  it("names the target's x0 decoder in its help text", () => {
    mountWith({ target: { ...Z_IMAGE, limits: { ...Z_IMAGE.limits, x0Decoder: { label: "TAESDXL tiny decoder", install: true } } } });
    const help = toggle().closest("label").getAttribute("title");
    expect(help).toContain("the TAESDXL tiny decoder");
    expect(help).not.toContain("TAEF1");
  });

  it("is off by default and seeds 0.1 when enabled", () => {
    const calls = mountWith();
    expect(toggle()).toBeTruthy();
    expect(toggle().checked).toBe(false);
    expect(field("Depth anchoring weight")).toBeUndefined();
    expect(field("Depth model")).toBeUndefined();
    act(() => toggle().click());
    expect(calls).toEqual([["depthAnchoringWeight", "0.1"]]);
  });

  // Review minor: a target that does not advertise depth anchoring offers neither the toggle nor
  // its knobs (even with a carried-over weight). Mutation: render the toggle unconditionally ⇒ red.
  it("offers no toggle or knobs for a target that does not support depth anchoring (SDXL)", () => {
    mountWith({ target: SDXL, draft: { ...VALID_DRAFT, depthAnchoringWeight: "0.1", depthAnchoringModel: "small" } });
    expect(container.textContent).toContain("Gradient checkpointing");
    expect(toggle()).toBeUndefined();
    expect(field("Depth anchoring weight")).toBeUndefined();
  });

  it("shows its knobs while enabled and clears the weight when disabled", () => {
    const calls = mountWith({ draft: { ...VALID_DRAFT, depthAnchoringWeight: "0.1", depthAnchoringModel: "small" } });
    expect(toggle().checked).toBe(true);
    expect(field("Depth anchoring weight").value).toBe("0.1");
    expect(field("Depth anchoring weight").getAttribute("max")).toBe("1");
    expect([...field("Depth model").options].map((o) => o.value)).toEqual(["small", "base", "large"]);
    expect(field("Depth every N steps").getAttribute("max")).toBe("16");
    expect(field("Depth window min")).toBeTruthy();
    expect(field("Depth window max")).toBeTruthy();
    act(() => toggle().click());
    expect(calls).toEqual([["depthAnchoringWeight", ""]]);
  });

  it("outlines an out-of-range alternation period", () => {
    mountWith({
      draft: { ...VALID_DRAFT, depthAnchoringWeight: "0.1", depthAnchoringModel: "small", depthAnchoringEvery: "40" },
    });
    expect(field("Depth every N steps").getAttribute("aria-invalid")).toBe("true");
  });
});

// sc-24832 (epic 2123): each body loss is an off-by-default advanced toggle offered only for a
// target that advertises it; checking it seeds the suggested weight; its knobs exist only while on.
describe("ConfigureJobPanel body losses", () => {
  const PROPORTION_ONLY = {
    id: "z_image_turbo_lora",
    name: "Z-Image-Turbo LoRA",
    baseModel: "z_image_turbo",
    limits: { supportsBodyProportionLoss: true },
  };
  const ALL = {
    ...PROPORTION_ONLY,
    limits: { supportsBodyProportionLoss: true, supportsBodyShapeLoss: true, supportsNormalLoss: true },
  };

  function toggle(text) {
    return [...container.querySelectorAll(".training-advanced-toggles label")]
      .find((node) => node.textContent.trim() === text)
      ?.querySelector("input[type=checkbox]");
  }
  function field(label) {
    return [...container.querySelectorAll("label")]
      .find((node) => node.textContent.trim().startsWith(label))
      ?.querySelector("input, select");
  }
  function mountWith({ target = PROPORTION_ONLY, draft = VALID_DRAFT, calls = [], report = null, onGenerate } = {}) {
    mount(
      <ConfigureJobPanel
        {...baseProps({
          showAdvancedConfig: true,
          selectedTarget: target,
          configDraft: draft,
          configValidity: validityFor(draft, { activeDataset: DATASET, selectedTarget: target, subjectMaskReport: report }),
          updateConfigDraft: (name, value) => calls.push([name, value]),
          subjectMaskReport: report,
          onGenerateSubjectMasks: onGenerate,
        })}
      />,
    );
    return calls;
  }

  // Restricted normals read the subject masks like subject-masked loss: the same coverage readout,
  // an error on the checkbox while coverage is incomplete, and "Generate subject masks" (shown once
  // when subject-masked loss is on too). Mutation: drop the restricted-normal affordance ⇒ red.
  it("offers subject-mask coverage and generation for restricted normals", () => {
    const partial = { items: [{ hasMask: true, empty: false }, { hasMask: true, empty: true }] };
    const draft = { ...VALID_DRAFT, normalWeight: "0.1", normalRestrictToSubject: true };
    let generated = 0;
    mountWith({ target: ALL, draft, report: partial, onGenerate: () => (generated += 1) });
    expect(field("Normals on the subject only").getAttribute("aria-invalid")).toBe("true");
    expect(container.querySelector("[data-testid=restricted-normal-masks]")).toBeTruthy();
    expect(container.querySelector("[data-testid=subject-mask-coverage]").textContent).toContain("1 of 2 images");
    const generate = [...container.querySelectorAll("button")].find((node) =>
      node.textContent.includes("Generate subject masks"),
    );
    act(() => generate.click());
    expect(generated).toBe(1);
    expect(container.textContent).toContain("Subject mask generation queued");
  });

  it("shows no mask readout for unrestricted normals, and one readout alongside subject-masked loss", () => {
    const partial = { items: [{ hasMask: false }] };
    mountWith({ target: ALL, draft: { ...VALID_DRAFT, normalWeight: "0.1" }, report: partial });
    expect(container.querySelector("[data-testid=subject-mask-coverage]")).toBeNull();
    mountWith({
      target: { ...ALL, limits: { ...ALL.limits, supportsSubjectMaskLoss: true } },
      draft: {
        ...VALID_DRAFT,
        normalWeight: "0.1",
        normalRestrictToSubject: true,
        subjectMaskLoss: true,
        subjectMaskBackgroundWeight: "0.1",
        subjectMaskSubjectWeight: "1",
      },
      report: partial,
    });
    expect(container.querySelectorAll("[data-testid=subject-mask-coverage]")).toHaveLength(1);
    expect(container.querySelector("[data-testid=restricted-normal-masks]")).toBeNull();
  });

  // Mutation: render every body toggle regardless of the target flag ⇒ the shape toggle appears ⇒ red.
  it("offers only the advertised losses, off by default, seeding 0.1 when enabled", () => {
    const calls = mountWith();
    expect(toggle("Body proportion loss").checked).toBe(false);
    expect(toggle("Body shape loss")).toBeUndefined();
    expect(toggle("Surface normals loss")).toBeUndefined();
    expect(field("Body proportion weight")).toBeUndefined();
    act(() => toggle("Body proportion loss").click());
    expect(calls).toEqual([["bodyProportionWeight", "0.1"]]);
  });

  it("shows each enabled loss's knobs and clears the weight when disabled", () => {
    const calls = mountWith({ target: ALL, draft: { ...VALID_DRAFT, bodyShapeWeight: "0.1", normalWeight: "0.2" } });
    expect(toggle("Body shape loss").checked).toBe(true);
    expect(field("Body shape weight").value).toBe("0.1");
    expect(field("Body shape weight").getAttribute("max")).toBe("1");
    // sc-2124: body shape keeps upstream's [0.4, 0.8].
    expect(field("Body shape window min").getAttribute("placeholder")).toBe("0.4");
    expect(field("Body shape window max").getAttribute("placeholder")).toBe("0.8");
    expect(field("Body shape every N steps").getAttribute("max")).toBe("16");
    expect(field("Body shape cosine gate")).toBeTruthy();
    expect(field("Surface normals weight").value).toBe("0.2");
    expect(field("Normals on the subject only")).toBeTruthy();
    expect(field("Body proportion weight")).toBeUndefined();
    act(() => toggle("Body shape loss").click());
    expect(calls).toEqual([["bodyShapeWeight", ""]]);
  });


  it("outlines an out-of-range alternation period", () => {
    mountWith({ draft: { ...VALID_DRAFT, bodyProportionWeight: "0.1", bodyProportionEvery: "40" } });
    expect(field("Body proportion every N steps").getAttribute("aria-invalid")).toBe("true");
  });
});

// sc-24833 (epic 2123): the VAE anchor and E-LatentLPIPS are off-by-default advanced toggles, offered
// only for a target whose platform trainer declares them (`limits.supportsVaeAnchorLoss` /
// `limits.supportsLatentLpipsLoss`). Checking one seeds weight 1; its knobs exist only while it is on,
// and an invalid knob is outlined.
describe("ConfigureJobPanel latent-space perceptual losses", () => {
  const Z_IMAGE = {
    id: "z_image_turbo_lora",
    name: "Z-Image-Turbo LoRA",
    baseModel: "z_image_turbo",
    limits: { supportsVaeAnchorLoss: true, supportsLatentLpipsLoss: true },
  };
  const LPIPS_ONLY = { ...Z_IMAGE, limits: { supportsLatentLpipsLoss: true } };
  const SDXL = { id: "sdxl_lora", name: "SDXL LoRA", baseModel: "sdxl", limits: { networkTypes: ["lora", "lokr"] } };

  function toggle(label) {
    return [...container.querySelectorAll(".training-advanced-toggles label")]
      .find((node) => node.textContent.trim() === `${label} loss`)
      ?.querySelector("input[type=checkbox]");
  }
  function field(label) {
    return [...container.querySelectorAll("label")]
      .find((node) => node.textContent.trim().startsWith(label))
      ?.querySelector("input, select");
  }
  function mountWith({ target = Z_IMAGE, draft = VALID_DRAFT, calls = [] } = {}) {
    mount(
      <ConfigureJobPanel
        {...baseProps({
          showAdvancedConfig: true,
          selectedTarget: target,
          configDraft: draft,
          configValidity: validityFor(draft, { activeDataset: DATASET, selectedTarget: target }),
          updateConfigDraft: (name, value) => calls.push([name, value]),
        })}
      />,
    );
    return calls;
  }

  it("is off by default and seeds weight 1 when enabled", () => {
    const calls = mountWith();
    for (const label of ["VAE anchor", "E-LatentLPIPS"]) {
      expect(toggle(label)).toBeTruthy();
      expect(toggle(label).checked).toBe(false);
      expect(field(`${label} weight`)).toBeUndefined();
    }
    act(() => toggle("VAE anchor").click());
    act(() => toggle("E-LatentLPIPS").click());
    expect(calls).toEqual([
      ["vaeAnchorWeight", "1"],
      ["latentLpipsWeight", "1"],
    ]);
  });

  // Mutation: render the toggles without the per-target support filter ⇒ red.
  it("offers each toggle only where the target declares that loss", () => {
    mountWith({ target: SDXL, draft: { ...VALID_DRAFT, vaeAnchorWeight: "1", latentLpipsWeight: "1" } });
    expect(container.textContent).toContain("Gradient checkpointing");
    expect(toggle("VAE anchor")).toBeUndefined();
    expect(toggle("E-LatentLPIPS")).toBeUndefined();
    expect(field("VAE anchor weight")).toBeUndefined();
    mountWith({ target: LPIPS_ONLY });
    expect(toggle("VAE anchor")).toBeUndefined();
    expect(toggle("E-LatentLPIPS")).toBeTruthy();
  });

  it("shows its knobs while enabled and clears the weight when disabled", () => {
    const calls = mountWith({ draft: { ...VALID_DRAFT, vaeAnchorWeight: "1" } });
    expect(toggle("VAE anchor").checked).toBe(true);
    expect(field("VAE anchor weight").value).toBe("1");
    expect(field("VAE anchor weight").getAttribute("max")).toBe("10");
    expect(field("VAE anchor window max").getAttribute("placeholder")).toBe("0.5");
    expect(field("VAE anchor every N steps").getAttribute("max")).toBe("16");
    expect(field("VAE anchor every N steps").getAttribute("placeholder")).toBe("1");
    expect(field("E-LatentLPIPS weight")).toBeUndefined();
    act(() => toggle("VAE anchor").click());
    expect(calls).toEqual([["vaeAnchorWeight", ""]]);
  });

  it("outlines an out-of-range knob", () => {
    mountWith({ draft: { ...VALID_DRAFT, latentLpipsWeight: "1", latentLpipsEvery: "40" } });
    expect(field("E-LatentLPIPS every N steps").getAttribute("aria-invalid")).toBe("true");
  });
});

// sc-24828 (epic 2123): subject-masked loss is an advanced toggle (on in the Z-Image character
// presets, sc-2124). While on, the two weight inputs and the dataset's mask coverage appear; an
// empty mask is an error on the toggle (it blocks Start), a missing one is generated when training
// starts, and incomplete coverage offers "Generate subject masks".
describe("ConfigureJobPanel subject-masked loss", () => {
  const fullReport = { items: [{ hasMask: true, empty: false }, { hasMask: true, empty: false }] };
  const partialReport = { items: [{ hasMask: true, empty: false }, { hasMask: true, empty: true }, { hasMask: false }] };
  function toggle() {
    return [...container.querySelectorAll(".training-advanced-toggles label")]
      .find((node) => node.textContent.includes("Subject-masked loss"))
      ?.querySelector("input[type=checkbox]");
  }
  function weightInput(label) {
    return [...container.querySelectorAll("label")]
      .find((node) => node.textContent.trim().startsWith(label))
      ?.querySelector("input");
  }
  function generateButton() {
    return [...container.querySelectorAll("button")].find((node) => node.textContent.includes("Generate subject masks"));
  }
  const onDraft = { ...VALID_DRAFT, subjectMaskLoss: true, subjectMaskBackgroundWeight: "0.1", subjectMaskSubjectWeight: "1" };
  // The toggle exists only for a target that advertises support (sc-24828 review).
  const MASK_TARGET = { ...TARGET, limits: { supportsSubjectMaskLoss: true } };
  const ctx = (report, target = MASK_TARGET) => ({ activeDataset: DATASET, selectedTarget: target, subjectMaskReport: report });
  const baseProps = (overrides = {}) => outerBaseProps({ selectedTarget: MASK_TARGET, ...overrides });

  it("is absent for a target that does not advertise it, and a carried-over true blocks Start", () => {
    // e.g. LTX-2.5 (prepared latent bundles) — no supportsSubjectMaskLoss limit.
    const ltx25 = { id: "ltx_2_5_video_lora", name: "LTX-2.5", baseModel: "ltx_2_5", ui: { subjectRestrictedNormalLoss: false }, limits: {} };
    const validity = validityFor(onDraft, ctx(fullReport, ltx25));
    mount(
      <ConfigureJobPanel
        {...baseProps({
          showAdvancedConfig: true,
          selectedTarget: ltx25,
          configDraft: onDraft,
          configValidity: validity,
          subjectMaskReport: fullReport,
        })}
      />,
    );
    expect(toggle()).toBeUndefined();
    expect(weightInput("Background weight")).toBeUndefined();
    expect(container.querySelector("[data-testid=subject-mask-coverage]")).toBeNull();
    expect(validity.ready).toBe(false);
    expect(validity.surfaced.some((entry) => entry.message.includes("does not support subject-masked loss"))).toBe(true);
    // Off on the same target is clean.
    expect(
      validityFor({ ...onDraft, subjectMaskLoss: false }, ctx(fullReport, ltx25)).surfaced.filter((entry) =>
        String(entry.message).includes("subject-masked"),
      ),
    ).toEqual([]);
  });

  it("is off by default with no weight inputs, and toggles the draft", () => {
    const calls = [];
    mount(
      <ConfigureJobPanel
        {...baseProps({ showAdvancedConfig: true, updateConfigDraft: (field, value) => calls.push([field, value]) })}
      />,
    );
    expect(toggle().checked).toBe(false);
    expect(weightInput("Background weight")).toBeUndefined();
    act(() => toggle().click());
    expect(calls).toEqual([["subjectMaskLoss", true]]);
  });

  it("shows the weights and full coverage without blocking", () => {
    const validity = validityFor(onDraft, ctx(fullReport));
    mount(
      <ConfigureJobPanel
        {...baseProps({ showAdvancedConfig: true, configDraft: onDraft, configValidity: validity, subjectMaskReport: fullReport })}
      />,
    );
    expect(toggle().checked).toBe(true);
    expect(weightInput("Background weight").value).toBe("0.1");
    expect(weightInput("Background weight").getAttribute("max")).toBe("1");
    expect(weightInput("Subject weight").value).toBe("1");
    expect(container.querySelector("[data-testid=subject-mask-coverage]").textContent).toContain("2 of 2 images");
    expect(generateButton()).toBeUndefined();
    expect(toggle().getAttribute("aria-invalid")).not.toBe("true");
  });

  it("flags incomplete coverage on the toggle and offers Generate subject masks", () => {
    let generated = 0;
    const validity = validityFor(onDraft, ctx(partialReport));
    mount(
      <ConfigureJobPanel
        {...baseProps({
          showAdvancedConfig: true,
          configDraft: onDraft,
          configValidity: validity,
          subjectMaskReport: partialReport,
          onGenerateSubjectMasks: () => {
            generated += 1;
          },
        })}
      />,
    );
    expect(toggle().getAttribute("aria-invalid")).toBe("true");
    expect(container.querySelector("[data-testid=subject-mask-coverage]").textContent).toContain(
      "1 of 3 images (1 found no subject)",
    );
    act(() => generateButton().click());
    expect(generated).toBe(1);
    expect(generateButton()).toBeUndefined();
    expect(container.textContent).toContain("Subject mask generation queued");
  });

  // sc-2124: a dataset whose images merely lack masks (none examined yet) trains as-is — the worker
  // generates them first — so the toggle is not flagged and the readout says so. Mutation: block on
  // `missing` instead of `empty` ⇒ red.
  it("does not block on images that only lack a mask, and says they are generated at start", () => {
    const ungenerated = { items: [{ hasMask: true, empty: false }, { hasMask: false }, { hasMask: false }] };
    const validity = validityFor(onDraft, ctx(ungenerated));
    mount(
      <ConfigureJobPanel
        {...baseProps({
          showAdvancedConfig: true,
          configDraft: onDraft,
          configValidity: validity,
          subjectMaskReport: ungenerated,
          onGenerateSubjectMasks: () => {},
        })}
      />,
    );
    expect(toggle().getAttribute("aria-invalid")).not.toBe("true");
    expect(validity.surfaced.filter((entry) => entry.field === "subjectMaskLoss")).toEqual([]);
    expect(container.querySelector("[data-testid=subject-mask-autogenerate]").textContent).toBe(
      "2 images without a subject mask get one generated with SAM3 when training starts.",
    );
    expect(generateButton()).toBeTruthy();
  });

  // sc-2124 review (E6): masks still to generate + no SAM3 segmenter ⇒ Start is blocked on the toggle
  // and the panel offers the segmenter like any other missing model. Mutation: drop the notice ⇒ red.
  it("offers the SAM3 segmenter and blocks Start when masks must be generated without it", () => {
    const ungenerated = { items: [{ hasMask: true, empty: false }, { hasMask: false }] };
    const SAM3 = { id: "sam3_person_segment", name: "SAM3 Person Segmenter", installState: "missing" };
    const validity = validityFor(onDraft, { ...ctx(ungenerated), subjectSegmenterMissing: true });
    mount(
      <ConfigureJobPanel
        {...baseProps({
          showAdvancedConfig: true,
          configDraft: onDraft,
          configValidity: validity,
          subjectMaskReport: ungenerated,
          missingSubjectSegmenterModels: [SAM3],
          onDownloadModel: () => {},
        })}
      />,
    );
    expect(container.textContent).toContain("SAM3 Person Segmenter");
    expect(container.textContent).toContain("Subject-masked training");
    expect(toggle().getAttribute("aria-invalid")).toBe("true");
    const start = [...container.querySelectorAll("button")].find((el) => el.textContent.includes("Start training"));
    expect(start.disabled).toBe(true);
  });

  it("outlines out-of-range weights", () => {
    const draft = { ...onDraft, subjectMaskBackgroundWeight: "1.5", subjectMaskSubjectWeight: "0" };
    mount(
      <ConfigureJobPanel
        {...baseProps({ showAdvancedConfig: true, configDraft: draft, configValidity: validityFor(draft, ctx(fullReport)) })}
      />,
    );
    expect(weightInput("Background weight").getAttribute("aria-invalid")).toBe("true");
    expect(weightInput("Subject weight").getAttribute("aria-invalid")).toBe("true");
  });
});

// sc-24831 (epic 2123): the identity / face-landmark losses are off-by-default advanced toggles,
// offered only for a target whose platform trainer declares them (`limits.supportsIdentityLoss` /
// `limits.supportsFaceLandmarkLoss`). Checking one seeds 0.1; its knobs exist only while it is on.
describe("ConfigureJobPanel face losses", () => {
  const Z_IMAGE = {
    id: "z_image_turbo_lora",
    name: "Z-Image-Turbo LoRA",
    baseModel: "z_image_turbo",
    limits: { supportsIdentityLoss: true },
  };
  const BOTH = { ...Z_IMAGE, limits: { supportsIdentityLoss: true, supportsFaceLandmarkLoss: true } };
  const SDXL = { id: "sdxl_lora", name: "SDXL LoRA", baseModel: "sdxl", limits: { networkTypes: ["lora", "lokr"] } };

  function toggle(text) {
    return [...container.querySelectorAll(".training-advanced-toggles label")]
      .find((node) => node.textContent.trim() === text)
      ?.querySelector("input[type=checkbox]");
  }
  function field(label) {
    return [...container.querySelectorAll("label")]
      .find((node) => node.textContent.trim().startsWith(label))
      ?.querySelector("input, select");
  }
  function mountWith({ target = Z_IMAGE, draft = VALID_DRAFT, calls = [] } = {}) {
    mount(
      <ConfigureJobPanel
        {...baseProps({
          showAdvancedConfig: true,
          selectedTarget: target,
          configDraft: draft,
          configValidity: validityFor(draft, { activeDataset: DATASET, selectedTarget: target }),
          updateConfigDraft: (name, value) => calls.push([name, value]),
        })}
      />,
    );
    return calls;
  }

  it("offers the identity loss off by default, seeds 0.1, and hides the landmark loss", () => {
    const calls = mountWith();
    expect(toggle("Identity loss").checked).toBe(false);
    expect(toggle("Face landmark loss")).toBeUndefined();
    expect(field("Identity loss weight")).toBeUndefined();
    act(() => toggle("Identity loss").click());
    expect(calls).toEqual([["identityLossWeight", "0.1"]]);
  });

  // Mutation: render the toggles unconditionally ⇒ red.
  it("offers no toggle or knobs for a target that supports neither (SDXL)", () => {
    mountWith({ target: SDXL, draft: { ...VALID_DRAFT, identityLossWeight: "0.1", faceLandmarkLossWeight: "0.1" } });
    expect(container.textContent).toContain("Gradient checkpointing");
    expect(toggle("Identity loss")).toBeUndefined();
    expect(toggle("Face landmark loss")).toBeUndefined();
    expect(field("Identity loss weight")).toBeUndefined();
    expect(field("Face landmark loss weight")).toBeUndefined();
  });

  it("shows each loss's knobs while enabled and outlines an invalid gate", () => {
    const calls = mountWith({
      target: BOTH,
      draft: {
        ...VALID_DRAFT,
        identityLossWeight: "0.1",
        identityLossReference: "dataset_average",
        identityLossMinCos: "2",
        faceLandmarkLossWeight: "0.1",
      },
    });
    expect(toggle("Identity loss").checked).toBe(true);
    expect(field("Identity loss weight").getAttribute("max")).toBe("1");
    expect(field("Identity loss every N steps").getAttribute("max")).toBe("16");
    expect([...field("Identity reference").options].map((o) => o.value)).toEqual(["dataset_average", "per_image"]);
    expect(field("Identity gate").getAttribute("aria-invalid")).toBe("true");
    expect(field("Face landmark loss weight").value).toBe("0.1");
    expect(field("Face landmark loss window max")).toBeTruthy();
    act(() => toggle("Face landmark loss").click());
    expect(calls).toEqual([["faceLandmarkLossWeight", ""]]);
  });
});

// Epic 2123 feature review: every technique toggle behaves like the noise toggles — visible wherever
// the target supports the technique, even on a combination the engine refuses (a Mage full base
// fine-tune, an LTX-2.5 workflow that generates no video). There the refusal names the loss's
// weight key: the toggle is outlined, the chip row says why, Start is blocked — and unticking the
// still-clickable toggle unblocks Start. E-LatentLPIPS decodes nothing, so only the full fine-tune
// refuses it; on the no-video LTX-2.5 workflow it must stay accepted. Mutation: gate any toggle on
// its combination refusal again (it disappears), attach a refusal to no field (the toggle is not
// outlined), or drop the full fine-tune refusal for E-LatentLPIPS ⇒ red.
describe("ConfigureJobPanel technique toggles on a refused combination", () => {
  // Sections refused by every scenario below.
  const SECTIONS = [
    ["Depth anchoring", "supportsDepthAnchoring"],
    ["Body proportion loss", "supportsBodyProportionLoss"],
    ["Body shape loss", "supportsBodyShapeLoss"],
    ["Surface normals loss", "supportsNormalLoss"],
    ["Identity loss", "supportsIdentityLoss"],
    ["Face landmark loss", "supportsFaceLandmarkLoss"],
    ["VAE anchor loss", "supportsVaeAnchorLoss"],
  ];
  // E-LatentLPIPS: refused only by the full fine-tune (it decodes no video stream).
  const LPIPS = ["E-LatentLPIPS loss", "supportsLatentLpipsLoss"];
  const supports = Object.fromEntries([...SECTIONS, LPIPS].map(([, limit]) => [limit, true]));
  const FULL_BASE = {
    id: "test_full_base_lora",
    name: "Full-base training fixture",
    baseModel: "test_full_base",
    limits: { networkTypes: ["lora", "lokr", "full"], ...supports },
  };
  const LTX25 = {
    id: "ltx_2_5_video_lora",
    name: "LTX-2.5 Video LoRA",
    baseModel: "ltx_2_5",
    ui: { noVideoLossWorkflows: ["t2a_lora"] },
    limits: { networkTypes: ["lora"], ltxWorkflows: ["t2v_lora", "t2a_lora"], ...supports },
  };

  function toggle(text) {
    return [...container.querySelectorAll(".training-advanced-toggles label")]
      .find((node) => node.textContent.trim() === text)
      ?.querySelector("input[type=checkbox]");
  }

  // The screen owns the draft; this harness plays that role so a click flows back through the real
  // validation rules into the panel, exactly as in the Training Studio.
  function Harness({ target, initial }) {
    const [draft, setDraft] = React.useState(initial);
    return (
      <ConfigureJobPanel
        {...baseProps({
          showAdvancedConfig: true,
          selectedTarget: target,
          configDraft: draft,
          configValidity: validityFor(draft, { activeDataset: DATASET, selectedTarget: target }),
          updateConfigDraft: (name, value) => setDraft((current) => ({ ...current, [name]: value })),
        })}
      />
    );
  }

  for (const [scenario, target, extra, reason, refused] of [
    ["a full base fine-tune", FULL_BASE, { networkType: "full" }, "not a full fine-tune", [...SECTIONS, LPIPS]],
    ["an LTX-2.5 no-video workflow", LTX25, { ltxWorkflow: "t2a_lora" }, "generates none", SECTIONS],
  ]) {
    it(`keeps every toggle clickable on ${scenario} and unblocks Start once it is unticked`, () => {
      for (const [label] of refused) {
        mount(<Harness target={target} initial={{ ...VALID_DRAFT, ...extra }} />);
        expect(submitButton().disabled, `${label}: Start is open before the toggle is ticked`).toBe(false);

        act(() => toggle(label).click());
        expect(toggle(label).checked, label).toBe(true);
        expect(toggle(label).getAttribute("aria-invalid"), label).toBe("true");
        expect(chips().some((chip) => chip.includes(reason)), `${label}: ${chips()}`).toBe(true);
        expect(submitButton().disabled, `${label}: Start is blocked while refused`).toBe(true);

        act(() => toggle(label).click());
        expect(toggle(label).checked, label).toBe(false);
        expect(chips(), label).toEqual([]);
        expect(submitButton().disabled, `${label}: Start unblocks once unticked`).toBe(false);
      }
    });

  }

  it("accepts E-LatentLPIPS on an LTX-2.5 no-video workflow (it decodes no video stream)", () => {
    mount(<Harness target={LTX25} initial={{ ...VALID_DRAFT, ltxWorkflow: "t2a_lora" }} />);
    act(() => toggle(LPIPS[0]).click());
    expect(toggle(LPIPS[0]).checked).toBe(true);
    expect(toggle(LPIPS[0]).getAttribute("aria-invalid")).not.toBe("true");
    expect(chips()).toEqual([]);
    expect(submitButton().disabled).toBe(false);
  });
});

// sc-24159 (epic 24107 E12): Qwen Image 2.1 is research/evaluation-only (Qwen RESEARCH licence) and
// an adapter trained from it inherits that. The restriction must be SHOWN before a run can start —
// a notice above the Start button with a required acceptance — not discovered afterwards.
describe("ConfigureJobPanel base-licence notice", () => {
  const LICENSED_TARGET = {
    id: "qwen_image_2_1_lora",
    name: "Qwen Image 2.1 LoRA",
    baseModel: "qwen_image_2_1",
    kernel: "qwen_image_2_1_lora",
    ui: {
      label: "Qwen Image 2.1 LoRA",
      license: "Qwen RESEARCH LICENSE AGREEMENT",
      licenseUrl: "https://huggingface.co/Qwen/Qwen-Image-2.1/blob/790c92633540aa0cb11d9abf19eb46d861714758/LICENSE",
      licenseNotice: "Non-commercial use only, meaning research or evaluation. Adapters inherit it.",
      requiresLicenseAcknowledgment: true,
    },
  };

  // `targetLicense` comes from the same helper the screen uses, so the fixture cannot drift from it.
  function licensedProps(licenseAcknowledged, onLicenseAcknowledgedChange = noop) {
    return baseProps({
      selectedTarget: LICENSED_TARGET,
      trainingTargets: [LICENSED_TARGET],
      targetLicense: trainingTargetLicense(LICENSED_TARGET),
      licenseAcknowledged,
      onLicenseAcknowledgedChange,
      configValidity: validityFor(VALID_DRAFT, {
        activeDataset: DATASET,
        selectedTarget: LICENSED_TARGET,
        licenseAcknowledged,
      }),
    });
  }

  it("shows the research licence before Start training and holds Start until it is accepted", () => {
    const changes = [];
    mount(<ConfigureJobPanel {...licensedProps(false, (value) => changes.push(value))} />);
    const notice = container.querySelector(".training-license-notice");
    expect(notice).toBeTruthy();
    expect(notice.textContent).toContain("Qwen RESEARCH LICENSE AGREEMENT");
    expect(notice.textContent).toContain("research or evaluation");
    expect(notice.querySelector("a")?.getAttribute("href")).toBe(LICENSED_TARGET.ui.licenseUrl);
    // The notice precedes the Start button in document order — it is read before the run starts.
    expect(
      notice.compareDocumentPosition(submitButton()) & Node.DOCUMENT_POSITION_FOLLOWING,
    ).toBeTruthy();
    expect(submitButton().disabled).toBe(true);
    expect(chips()).toContain("Accept Qwen RESEARCH LICENSE AGREEMENT to train.");

    const checkbox = notice.querySelector("input[type=checkbox]");
    expect(checkbox.checked).toBe(false);
    act(() => checkbox.click());
    expect(changes).toEqual([true]);
  });

  it("enables Start once the licence is accepted", () => {
    mount(<ConfigureJobPanel {...licensedProps(true)} />);
    expect(container.querySelector(".training-license-notice input[type=checkbox]").checked).toBe(true);
    expect(submitButton().disabled).toBe(false);
  });

  it("renders no licence notice for a target without a licence restriction", () => {
    mount(<ConfigureJobPanel {...baseProps()} />);
    expect(container.querySelector(".training-license-notice")).toBeNull();
    expect(submitButton().disabled).toBe(false);
  });
});

// SW-7103: MiniMax-H3-Image trains over an installed tier; the panel offers the target's advertised
// tiers and writes the choice to the draft. Targets without `limits.baseTiers` show no picker.
describe("ConfigureJobPanel base tier picker", () => {
  const baseTierSelect = () =>
    [...container.querySelectorAll("label")]
      .find((label) => label.textContent.startsWith("Base tier"))
      ?.querySelector("select");

  it("offers the advertised tiers and updates the draft", () => {
    const changes = [];
    mount(
      <ConfigureJobPanel
        {...baseProps({
          showAdvancedConfig: true,
          baseTierOptions: ["auto", "bf16", "q8", "q4"],
          configDraft: { ...VALID_DRAFT, baseTier: "auto" },
          updateConfigDraft: (key, value) => changes.push([key, value]),
        })}
      />,
    );
    const select = baseTierSelect();
    expect(select).toBeTruthy();
    expect([...select.options].map((option) => option.value)).toEqual(["auto", "bf16", "q8", "q4"]);
    expect(select.value).toBe("auto");
    act(() => {
      select.value = "q4";
      select.dispatchEvent(new Event("change", { bubbles: true }));
    });
    expect(changes).toContainEqual(["baseTier", "q4"]);
  });

  it("shows no picker for a target without tiers", () => {
    mount(<ConfigureJobPanel {...baseProps({ showAdvancedConfig: true })} />);
    expect(baseTierSelect()).toBeUndefined();
  });
});

// sc-24161 review: a target the host cannot run is disabled in the picker with the host-specific
// reason (off-Mac: the MLX-only edit kernel reads "Apple Silicon only").
describe("ConfigureJobPanel host-blocked targets", () => {
  it("disables a blocked target and labels it with the supplied reason", () => {
    mount(
      <ConfigureJobPanel
        {...baseProps({
          trainingTargets: [
            { id: "t1", name: "Target One" },
            { id: "edit", name: "Qwen Edit", kernel: "qwen_image_2_1_edit_lora" },
          ],
          macTargetBlocked: (target) => target.id === "edit",
          targetBlockedLabel: () => " — Apple Silicon only",
        })}
      />,
    );
    const option = [...container.querySelectorAll("option")].find((node) => node.value === "edit");
    expect(option.disabled).toBe(true);
    expect(option.textContent).toContain("Apple Silicon only");
    const free = [...container.querySelectorAll("option")].find((node) => node.value === "t1");
    expect(free.disabled).toBe(false);
  });
});

it.each(["pending", "server-required"])("blocks training while feedback is %s", (state) => {
  const submitTrainingJob = vi.fn();
  mount(<ConfigureJobPanel {...baseProps({ submitTrainingJob, trainingFeedback: { state } })} />);
  expect(submitButton().disabled).toBe(true);
  if (state === "pending") expect(container.querySelector('[role="status"]')).toBeNull();
  else expect(container.textContent).toContain("Reconnect to continue");
  act(() => submitButton().click());
  expect(submitTrainingJob).not.toHaveBeenCalled();
  mount(<ConfigureJobPanel {...baseProps({ submitTrainingJob, trainingFeedback: { state: "valid" } })} />);
  expect(submitButton().disabled).toBe(false);
  act(() => submitButton().click());
  expect(submitTrainingJob).toHaveBeenCalledTimes(1);
});

describe("Training Studio controls the engine fixes or ignores (SW-7507)", () => {
  const labelFor = (text) =>
    Array.from(container.querySelectorAll("label")).find((label) => label.textContent.trim().startsWith(text)) ?? null;
  const inputFor = (text) => labelFor(text)?.querySelector("input, select") ?? null;

  // Mutation that reds this: the LTX condition inputs back to editable inputs fed by the draft.
  it("shows the LTX workflow's fixed condition values read-only and keeps the tensor key editable", () => {
    const selectedTarget = trainingTargets.targets.find((target) => target.id === "ltx_2_5_video_lora");
    const activeDataset = { id: "ds_ltx", name: "Clips" };
    let draft = {
      ...configDraftFromTarget(selectedTarget, activeDataset, ["auto"]),
      ltxWorkflow: "av2av_ic_lora",
      // A stale draft: the panel must show (and the run must submit) the workflow's values.
      ltxVideo: { isGenerated: true, conditions: [{ type: "reference", probability: 0.3, tensorKey: "clip_ref" }] },
      ltxAudio: null,
    };
    const updateConfigDraft = (key, value) => {
      draft = { ...draft, [key]: value };
    };
    mount(<ConfigureJobPanel {...baseProps({ selectedTarget, activeDataset, configDraft: draft, updateConfigDraft })} />);
    const section = container.querySelector('[aria-label="LTX-2.5 workflow"]');
    const inputs = (text) =>
      Array.from(section.querySelectorAll("label"))
        .filter((label) => label.textContent.trim().startsWith(text))
        .map((label) => label.querySelector("input"));
    const [videoProbability, audioProbability] = inputs("Reference probability");
    const [videoSpatial, audioSpatial] = inputs("Spatial scale factor");
    const [videoTemporal, audioTemporal] = inputs("Temporal scale factor");
    expect([videoProbability.value, videoSpatial.value, videoTemporal.value]).toEqual(["1", "32", "8"]);
    expect([audioProbability.value, audioSpatial.value, audioTemporal.value]).toEqual(["1", "1", "4"]);
    for (const input of [videoProbability, videoSpatial, videoTemporal, audioProbability, audioSpatial, audioTemporal]) {
      expect(input.readOnly).toBe(true);
    }
    const [videoKey] = inputs("Tensor key");
    expect(videoKey.readOnly).toBe(false);
    expect(videoKey.value).toBe("clip_ref");
    act(() => setInput(videoKey, "my_ref"));
    const sent = trainingConfigSnapshot({ activeDataset, configDraft: draft, selectedTarget }).config.advanced;
    expect(sent.ltxVideo.conditions).toEqual([
      { type: "reference", probability: 1, tensorKey: "my_ref", spatialScaleFactor: 32, temporalScaleFactor: 8 },
    ]);
  });

  // Mutation that reds this: the d_coef control's `visible` constant (always or never shown).
  it("offers Prodigy's d_coef only with Prodigy", () => {
    const props = (optimizer) =>
      baseProps({
        showAdvancedConfig: true,
        visibleOptimizerOptions: ["adamw", "prodigyopt"],
        configDraft: { ...VALID_DRAFT, optimizer, optimizerDCoef: "1" },
      });
    mount(<ConfigureJobPanel {...props("prodigyopt")} />);
    expect(inputFor("Prodigy d_coef")?.value).toBe("1");
    mount(<ConfigureJobPanel {...props("adamw")} />);
    expect(inputFor("Prodigy d_coef")).toBeNull();
  });

  // Mutation that reds this: either old tooltip ("Optimizer steps accumulated…", "-1 lets LyCORIS
  // pick the largest factor…").
  it("describes gradient accumulation and the LoKr factor as the trainers apply them", () => {
    mount(
      <ConfigureJobPanel
        {...baseProps({
          showAdvancedConfig: true,
          showNetworkType: true,
          isLokrNetwork: true,
          networkTypeOptions: ["lora", "lokr"],
          configDraft: { ...VALID_DRAFT, networkType: "lokr", decomposeFactor: "-1" },
        })}
      />,
    );
    expect(labelFor("Gradient accumulation").title).toContain("averaged");
    const lokr = labelFor("LoKr factor").title;
    expect(lokr).toContain("most balanced divisor pair");
    expect(lokr).not.toContain("largest factor");
  });
});
