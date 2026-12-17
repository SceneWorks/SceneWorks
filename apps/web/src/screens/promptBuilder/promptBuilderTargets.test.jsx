vi.mock("../../hooks/usePortableFeedback.js", () => ({ usePortableFeedback: () => ({ state: "valid" }) }));
import React, { act } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { CharacterGenerationPanel } from "../characterPanels.jsx";
import { mountRoot, unmountRoot } from "../../testUtils/dom.js";
import { createStudioStateStore } from "../../simple/useStudioState.js";
import { advancedLastSelection, promptBuilderTargets, simpleLastSelection } from "./promptBuilderTargets.js";
import { promptBuilderSupportsModel, useLaunchOutsidePromptBuilder } from "./usePromptBuilderLaunch.js";

// SW-7473: which studios and models the main-navigation entry offers, the one model rule every
// launch point shares, and the Character Studio Angles/Poses prompt box. SW-7474 lets
// structured-prompt models in (the builder writes their directive lines) and routes negatives.

const IMAGE_MODELS = [
  { id: "z_image_turbo", name: "Z-Image", type: "image" },
  { id: "qwen_edit", name: "Qwen Edit", type: "image", capabilities: ["edit_image"] },
  { id: "ideogram_4", name: "Ideogram 4", type: "image", structuredPrompt: true },
];
const VIDEO_MODELS = [
  { id: "wan_t2v", name: "Wan", type: "video", capabilities: ["text_to_video"] },
  { id: "wan_i2v", name: "Wan I2V", type: "video", capabilities: ["image_to_video"] },
  // A promptless model: it has no prompt box for the builder to write into.
  { id: "image_conditioned_video", name: "Image-conditioned video", type: "video", capabilities: ["image_to_video"], promptless: true },
];
const catalogs = { imageModels: IMAGE_MODELS, videoModels: VIDEO_MODELS, caps: undefined };
const ids = (models) => models.map((model) => model.id);

describe("promptBuilderSupportsModel (SW-7473)", () => {
  it("leaves out promptless models only (SW-7474: structured-prompt models are offered)", () => {
    expect(promptBuilderSupportsModel({ id: "ideogram_4", structuredPrompt: true })).toBe(true);
    expect(promptBuilderSupportsModel({ id: "image_conditioned_video", promptless: true })).toBe(false);
    expect(promptBuilderSupportsModel({ id: "z_image_turbo" })).toBe(true);
    expect(promptBuilderSupportsModel({ id: "tagger", captionStyle: "tags" })).toBe(true);
    // No model resolved yet: the button does not flicker away while the catalog loads.
    expect(promptBuilderSupportsModel(null)).toBe(true);
  });
});

describe("promptBuilderTargets (SW-7473)", () => {
  it("offers Image, Video and Character Studio in the Advanced shell, Image and Video in Simple", () => {
    expect(promptBuilderTargets("advanced", catalogs).map((target) => [target.view, target.label])).toEqual([
      ["Image", "Image Studio"], ["Video", "Video Studio"], ["Characters", "Character Studio"],
    ]);
    expect(promptBuilderTargets("simple", catalogs).map((target) => [target.view, target.label])).toEqual([
      ["image", "Image Studio"], ["video", "Video Studio"],
    ]);
  });

  it("offers each studio's models for the mode it was left in, never a promptless model", () => {
    const [image, video, character] = promptBuilderTargets("advanced", catalogs);
    expect(ids(image.models)).toEqual(["z_image_turbo", "ideogram_4"]);
    expect(ids(video.models)).toEqual(["wan_t2v"]);
    expect(ids(character.models)).toEqual(["z_image_turbo", "qwen_edit", "ideogram_4"]);

    const lastSelection = (view) => (view === "Image" ? { mode: "edit_image" } : { mode: "image_to_video" });
    const [editImage, i2v] = promptBuilderTargets("advanced", { ...catalogs, lastSelection });
    expect(ids(editImage.models)).toEqual(["qwen_edit"]);
    expect(ids(i2v.models)).toEqual(["wan_i2v"]);
    // Simple Video follows the same rule as the Advanced studio.
    const [, simpleI2v] = promptBuilderTargets("simple", { ...catalogs, lastSelection: () => ({ mode: "image_to_video" }) });
    expect(ids(simpleI2v.models)).toEqual(["wan_i2v"]);
  });

  it("SW-7478/SW-7479: Advanced Image Studio outside Edit mode, Video Studio, Character Studio and Simple Image Studio run a Batch Roulette", () => {
    expect(promptBuilderTargets("advanced", catalogs).map((target) => [target.view, target.batch, target.batchList])).toEqual([
      ["Image", true, undefined], ["Video", true, false], ["Characters", true, false],
    ]);
    const editMode = () => ({ mode: "edit_image" });
    expect(promptBuilderTargets("advanced", { ...catalogs, lastSelection: editMode })[0].batch).toBe(false);
    expect(promptBuilderTargets("advanced", { ...catalogs, lastSelection: () => ({ mode: "character_image" }) })[0].batch).toBe(true);
    // Simple Image and Video Studio run one with no prompt-batch list.
    expect(promptBuilderTargets("simple", catalogs).map((target) => [target.view, target.batch, target.batchList])).toEqual([
      ["image", true, false], ["video", true, false],
    ]);
  });

  it("preselects the studio's last model while it is still offered, otherwise the first offered", () => {
    const pick = (lastSelection) => promptBuilderTargets("simple", { ...catalogs, lastSelection }).map((target) => target.defaultModelId);
    expect(pick(() => ({}))).toEqual(["z_image_turbo", "wan_t2v"]);
    expect(pick((view) => (view === "video" ? { mode: "image_to_video", model: "wan_i2v" } : { model: "z_image_turbo" }))).toEqual(["z_image_turbo", "wan_i2v"]);
    // A last-selected structured model is offered (SW-7474); one the video studio lacks is not.
    expect(pick(() => ({ model: "ideogram_4" }))).toEqual(["ideogram_4", "wan_t2v"]);
    expect(pick(() => ({ model: "image_conditioned_video" }))).toEqual(["z_image_turbo", "wan_t2v"]);
  });

  it("reads the last selection from the Advanced settings snapshot and the Simple studio store", () => {
    localStorage.clear();
    localStorage.setItem("sceneworks-studio-video-project-1", JSON.stringify({ mode: "image_to_video", model: "wan_i2v" }));
    expect(advancedLastSelection("project-1")("Video")).toEqual({ mode: "image_to_video", model: "wan_i2v" });
    expect(advancedLastSelection("project-1")("Characters")).toEqual({});

    const store = createStudioStateStore();
    store.values.set("image:model", "qwen_edit");
    store.values.set("image:mode", "edit_image");
    expect(simpleLastSelection(store)("image")).toEqual({ mode: "edit_image", model: "qwen_edit" });
    localStorage.clear();
  });
});

describe("useLaunchOutsidePromptBuilder (SW-7473)", () => {
  let root;
  let container;
  beforeEach(() => {
    globalThis.IS_REACT_ACT_ENVIRONMENT = true;
    ({ root, container } = mountRoot());
  });
  afterEach(() => unmountRoot(root, container));

  it("hides a prompt-builder launch from the other launch consumers, keeping the launch before it", async () => {
    const seen = [];
    function Consumer({ launch }) {
      seen.push(useLaunchOutsidePromptBuilder(launch));
      return null;
    }
    const recipe = { id: "recipe", view: "Video", recipe: {} };
    const built = { id: "built", view: "Video", promptBuilder: { result: { prompt: "p", mode: "replace" } } };
    const next = { id: "next", view: "Video", presetId: "preset" };
    const last = () => seen[seen.length - 1];

    await act(async () => root.render(<Consumer launch={built} />));
    expect(last()).toBeNull();
    await act(async () => root.render(<Consumer launch={recipe} />));
    expect(last()).toBe(recipe);
    await act(async () => root.render(<Consumer launch={built} />));
    expect(last()).toBe(recipe);
    await act(async () => root.render(<Consumer launch={next} />));
    expect(last()).toBe(next);
    await act(async () => root.render(<Consumer launch={null} />));
    expect(last()).toBeNull();
  });
});

const PANEL_MODE = {
  eyebrow: "Angle set",
  defaultNegativePrompt: "",
  identityStructureMode: "angleSet",
  referenceRole: "angle-set-reference",
  referenceNoun: "angle-set reference",
  jobPredicate: () => false,
  title: () => "Turnaround",
  seedPrompt: () => "a seeded prompt",
  renderIntro: () => null,
  useController: () => ({
    controls: null, advancedExtras: {}, isReady: true, canSubmit: true, submitLabel: "Generate", expectedThumbnailCount: () => 0,
  }),
};

describe("Character Studio Angles/Poses prompt box (SW-7473)", () => {
  let root;
  let container;
  beforeEach(() => {
    globalThis.IS_REACT_ACT_ENVIRONMENT = true;
    ({ root, container } = mountRoot());
  });
  afterEach(() => unmountRoot(root, container));

  async function renderPanel(model, launchPromptBuilder, mode = PANEL_MODE) {
    await act(async () => root.render(
      <CharacterGenerationPanel
        addCharacterReference={vi.fn()}
        approvedReferences={[]}
        catalog={[]}
        createImageJob={vi.fn()}
        importAsset={vi.fn()}
        launchPromptBuilder={launchPromptBuilder}
        mode={mode}
        model={model}
        models={[model]}
        selectedCharacter={{ id: "char_1", name: "Ada" }}
      />,
    ));
  }
  // The panel's first textarea is its prompt (the negative prompt sits in the collapsed advanced options).
  const promptBox = () => container.querySelector("section.character-section textarea");

  it("opens the builder for Character Studio and the panel's backbone, and writes the panel's own prompt", async () => {
    const launchPromptBuilder = vi.fn();
    await renderPanel({ id: "instantid_realvisxl", name: "InstantID RealVisXL", ui: { viewAngles: ["front"] } }, launchPromptBuilder);
    expect(promptBox().value).toBe("a seeded prompt");
    await act(async () => container.querySelector('button[data-tool="promptBuilder"]').click());
    expect(launchPromptBuilder).toHaveBeenCalledTimes(1);
    const launch = launchPromptBuilder.mock.calls[0][0];
    expect([launch.studioLabel, launch.model?.name]).toEqual(["Character Studio", "InstantID RealVisXL"]);

    await act(async () => launch.onReturn({ prompt: "a red coat", mode: "append" }));
    expect(promptBox().value).toBe("a seeded prompt, a red coat");
    await act(async () => launch.onReturn({ prompt: "a blue coat", mode: "replace" }));
    expect(promptBox().value).toBe("a blue coat");
  });

  // SW-7474 AC2: the result's negative phrases are added to the panel's negative prompt box, kept
  // with its seeded default, in Replace and Append alike (Replace replaces the prompt only); a phrase
  // already there is not repeated, and a result without negatives leaves the box alone.
  it("adds the result's negative phrases to the panel's seeded negative prompt", async () => {
    const launchPromptBuilder = vi.fn();
    await renderPanel(
      { id: "instantid_realvisxl", name: "InstantID RealVisXL", ui: { viewAngles: ["front"] } },
      launchPromptBuilder,
      { ...PANEL_MODE, defaultNegativePrompt: "lowres, bad anatomy" },
    );
    await act(async () => container.querySelector('button[data-tool="promptBuilder"]').click());
    const launch = launchPromptBuilder.mock.calls[0][0];
    await act(async () => container.querySelector(".character-advanced button").click());
    const negativeBox = () => container.querySelector(".character-advanced textarea");
    expect(negativeBox().value).toBe("lowres, bad anatomy");

    await act(async () => launch.onReturn({ prompt: "a red coat", negative: "beard, stubble", mode: "replace" }));
    expect(promptBox().value).toBe("a red coat");
    expect(negativeBox().value).toBe("lowres, bad anatomy, beard, stubble");
    await act(async () => launch.onReturn({ prompt: "a red coat", negative: "Beard, extra fingers", mode: "append" }));
    expect(negativeBox().value).toBe("lowres, bad anatomy, beard, stubble, extra fingers");
    await act(async () => launch.onReturn({ prompt: "a red coat", negative: "", mode: "replace" }));
    expect(negativeBox().value).toBe("lowres, bad anatomy, beard, stubble, extra fingers");
  });

  it("shows the button for a structured-prompt backbone (SW-7474), and none without a builder", async () => {
    await renderPanel({ id: "ideogram_4", name: "Ideogram 4", structuredPrompt: true }, vi.fn());
    expect(container.querySelector('button[data-tool="promptBuilder"]')).not.toBeNull();
    await renderPanel({ id: "instantid_realvisxl", name: "InstantID RealVisXL" }, null);
    expect(container.querySelector('button[data-tool="promptBuilder"]')).toBeNull();
  });
});
