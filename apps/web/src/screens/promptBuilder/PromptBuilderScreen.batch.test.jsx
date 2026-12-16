import React, { act } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { appConfirm } from "../../appConfirm.jsx";
import { AppStaticContext } from "../../context/AppContext.js";
import { click, mountRoot, unmountRoot } from "../../testUtils/dom.js";
import { PROMPT_BUILDER_BATCH } from "./batchRoulette.js";
import { REPLACE_UNSAVED_BATCH_CONFIRM } from "./BatchRoulettePanel.jsx";
import { DISCARD_PROMPT_BUILD_CONFIRM, PromptBuilderScreen } from "./PromptBuilderScreen.jsx";
import { createRng } from "./roulette.js";

// SW-7478: Batch Roulette driven through the real builder screen with a seeded random source.
vi.mock("../../appConfirm.jsx", () => {
  const appConfirm = vi.fn(() => Promise.resolve(false));
  return { appConfirm, useConfirm: () => appConfirm, ConfirmHost: () => null };
});

let root;
let container;
let onClose;
let onReturn;
let createPromptBatch;

beforeEach(() => {
  globalThis.IS_REACT_ACT_ENVIRONMENT = true;
  ({ root, container } = mountRoot());
  onClose = vi.fn();
  onReturn = vi.fn();
  createPromptBatch = vi.fn(async (payload) => ({ id: "batch-1", ...payload }));
  appConfirm.mockReset();
  appConfirm.mockImplementation(() => Promise.resolve(false));
});

afterEach(async () => {
  await unmountRoot(root, container);
  vi.clearAllMocks();
});

async function renderBuilder({ seed = 1, studioLabel = "Image Studio", promptBatches = [], batchText, app = {}, model = null, studio, ...options } = {}) {
  const batch = "batch" in options ? options.batch : true;
  const value = { registerLeaveGuard: () => () => {}, createPromptBatch, promptBatches, activeProject: { id: "project-1" }, ...app };
  await act(async () => {
    root.render(
      <AppStaticContext.Provider value={value}>
        <PromptBuilderScreen launch={{ studio, shell: options.shell ?? "advanced", studioLabel, model, onReturn, batch, batchText, batchList: options.batchList, batchReason: options.batchReason }} onClose={onClose} rng={createRng(seed)} />
      </AppStaticContext.Provider>,
    );
  });
}

const builder = () => document.querySelector('.prompt-builder[role="dialog"]');
const byLabel = (label) => builder().querySelector(`button[aria-label="${label}"]`);
const buttonByText = (text) => [...builder().querySelectorAll("button")].find((button) => button.textContent.trim() === text);
const generateButton = () => [...builder().querySelectorAll(".prompt-builder-batch button")].find((button) => button.textContent.startsWith("Generate"));
const stepText = (stepId) => builder().querySelector(`#prompt-builder-text-${stepId}`).value;
const listed = () => [...builder().querySelectorAll(".prompt-builder-batch-list li .prompt-builder-batch-prompt")].map((item) => item.textContent);
const panel = () => builder().querySelector(".prompt-builder-batch");

async function setCount(value) {
  const input = builder().querySelector("#prompt-builder-batch-count");
  const setter = Object.getOwnPropertyDescriptor(window.HTMLInputElement.prototype, "value").set;
  await act(async () => {
    setter.call(input, value);
    input.dispatchEvent(new Event("input", { bubbles: true }));
  });
}

// Roll once, pin Subject and Environment, and open Batch Roulette: a consistent character in a
// consistent place, everything else free.
async function pinnedCharacter() {
  await click(buttonByText("Roulette"));
  await click(byLabel("Pin Subject step"));
  await click(byLabel("Pin Environment step"));
  await click(buttonByText("Batch Roulette"));
  return { subject: stepText("subject"), environment: stepText("environment") };
}

describe("Batch Roulette in the Prompt Builder (SW-7478)", () => {
  it("AC1: N = 4 lists 4 distinct prompts that keep the pinned Subject and Environment", async () => {
    await renderBuilder({ seed: 5 });
    const toggle = buttonByText("Batch Roulette");
    expect(toggle.getAttribute("aria-expanded")).toBe("false");
    expect(panel()).toBeNull();
    const pinned = await pinnedCharacter();
    expect(toggle.getAttribute("aria-expanded")).toBe("true");
    expect(panel().getAttribute("aria-label")).toBe("Batch Roulette");
    // Nothing is listed (and nothing can run) before a roll.
    expect(listed()).toEqual([]);
    expect(generateButton().disabled).toBe(true);
    await setCount("4");
    await click(buttonByText("Roll batch"));
    const prompts = listed();
    expect(prompts).toHaveLength(4);
    expect(new Set(prompts).size).toBe(4);
    for (const prompt of prompts) {
      expect(prompt).toContain(pinned.subject);
      expect(prompt).toContain(pinned.environment);
    }
    expect(builder().querySelector(".prompt-builder-batch-status").textContent).toBe("Rolled 4 prompts.");
    expect(builder().querySelector(".prompt-builder-batch-duplicates")).toBeNull();
    // Each entry's controls name their entry, and the build on screen is untouched by the batch.
    expect(byLabel("Reroll prompt 4")).not.toBeNull();
    expect(byLabel("Remove prompt 1")).not.toBeNull();
    expect(stepText("subject")).toBe(pinned.subject);
    expect(generateButton().textContent).toBe("Generate 4");
    expect(generateButton().disabled).toBe(false);
  });

  it("AC1: Reroll and Remove change only their own entry", async () => {
    await renderBuilder({ seed: 6 });
    await pinnedCharacter();
    await click(buttonByText("Roll batch"));
    const before = listed();
    await click(byLabel("Reroll prompt 2"));
    const rerolled = listed();
    expect(rerolled[0]).toBe(before[0]);
    expect(rerolled[2]).toBe(before[2]);
    expect(rerolled[3]).toBe(before[3]);
    expect(rerolled[1]).not.toBe(before[1]);
    expect(new Set(rerolled).size).toBe(4);
    expect(builder().querySelector(".prompt-builder-batch-status").textContent).toBe("Rerolled prompt 2.");
    await click(byLabel("Remove prompt 3"));
    expect(listed()).toEqual([rerolled[0], rerolled[1], rerolled[3]]);
    // Focus moves to the entry that took the removed one's place.
    expect(document.activeElement).toBe(byLabel("Remove prompt 3"));
    expect(builder().querySelector(".prompt-builder-batch-status").textContent).toBe("Removed prompt 3. 3 prompts left.");
  });

  it("says how many prompts repeat when the pins leave too few combinations", async () => {
    await renderBuilder({ seed: 7 });
    await click(buttonByText("Roulette"));
    for (const step of ["Subject", "Pose", "Clothing", "Style", "Environment", "Camera and light"]) {
      await click(byLabel(`Pin ${step} step`));
    }
    await click(buttonByText("Batch Roulette"));
    await setCount("3");
    await click(buttonByText("Roll batch"));
    expect(new Set(listed()).size).toBe(1);
    const warning = builder().querySelector(".prompt-builder-batch-duplicates").textContent;
    expect(warning).toContain("2 of 3 prompts repeat an earlier one");
    // It says what happened (every try repeated) without claiming the pins are the cause, which a
    // run of unlucky rolls can also produce (SW-7483).
    expect(warning).toContain("12 rolls each found no different prompt");
    expect(warning).not.toContain("leave too few combinations");
  });

  it("AC2: Generate saves the list as a prompt batch and returns it to the studio, each entry its own prompt", async () => {
    await renderBuilder({ seed: 8 });
    await pinnedCharacter();
    await click(buttonByText("Roll batch"));
    await click(byLabel("Remove prompt 4"));
    const prompts = listed();
    await click(generateButton());
    expect(createPromptBatch).toHaveBeenCalledTimes(1);
    const [payload] = createPromptBatch.mock.calls[0];
    expect(payload).toMatchObject({ scope: "global", prompts, tags: [], variables: [], lastValues: {} });
    expect(payload.name).toMatch(/^Batch Roulette /);
    expect(onReturn).toHaveBeenCalledWith({
      mode: PROMPT_BUILDER_BATCH,
      prompts: prompts.map((prompt) => ({ prompt, negativePrompt: "" })),
      negative: "",
      batch: { id: "batch-1", ...payload },
    });
    expect(onClose).toHaveBeenCalledTimes(1);
  });

  it("reuses the saved prompt batch when a refused delivery is retried on the same list, and saves again after a change", async () => {
    // The main-navigation entry answers false when the page being left refuses the move.
    onReturn.mockResolvedValueOnce(false).mockResolvedValueOnce(false);
    await renderBuilder({ seed: 12 });
    await pinnedCharacter();
    await click(buttonByText("Roll batch"));
    await click(generateButton());
    expect(onClose).not.toHaveBeenCalled();
    expect(createPromptBatch).toHaveBeenCalledTimes(1);
    const first = onReturn.mock.calls[0][0];

    await click(generateButton());
    expect(createPromptBatch).toHaveBeenCalledTimes(1);
    expect(onReturn).toHaveBeenCalledTimes(2);
    expect(onReturn.mock.calls[1][0]).toEqual(first);

    // A changed list is a different batch: it is saved again.
    await click(byLabel("Reroll prompt 1"));
    await click(generateButton());
    expect(createPromptBatch).toHaveBeenCalledTimes(2);
    expect(createPromptBatch.mock.calls[1][0].prompts).toEqual(listed());
    expect(onReturn.mock.calls[2][0].prompts).toEqual(listed().map((prompt) => ({ prompt, negativePrompt: "" })));
    expect(onClose).toHaveBeenCalledTimes(1);
  });

  it("keeps the builder open with the list when the prompt batch cannot be saved", async () => {
    createPromptBatch.mockRejectedValueOnce(new Error("disk full"));
    await renderBuilder({ seed: 9 });
    await pinnedCharacter();
    await click(buttonByText("Roll batch"));
    await click(generateButton());
    expect(onReturn).not.toHaveBeenCalled();
    expect(onClose).not.toHaveBeenCalled();
    expect(builder().querySelector('.prompt-builder-batch [role="alert"]').textContent).toBe("Could not save the prompt batch: disk full");
    expect(listed()).toHaveLength(4);
  });

  // SW-7509: the save holds the list as it was when Generate was pressed, so a list change before
  // it resolves drops that Generate: the removed or replaced prompt is never submitted.
  it.each([
    ["removing an entry", () => byLabel("Remove prompt 2"), (before, after) => !after.includes(before[1])],
    ["rerolling an entry", () => byLabel("Reroll prompt 2"), (before, after) => !after.includes(before[1])],
    ["clearing the list", () => buttonByText("Clear list"), (before, after) => after.length === 0],
  ])("SW-7509: %s while Generate is saving never submits the old prompt", async (_, control, changed) => {
    let resolveSave;
    createPromptBatch.mockImplementationOnce((payload) => new Promise((resolve) => {
      resolveSave = () => resolve({ id: "batch-1", ...payload });
    }));
    const deletePromptBatch = vi.fn(() => Promise.resolve());
    await renderBuilder({ seed: 13, app: { deletePromptBatch } });
    await pinnedCharacter();
    await click(buttonByText("Roll batch"));
    const before = listed();
    await click(generateButton());
    expect(createPromptBatch).toHaveBeenCalledTimes(1);
    expect(createPromptBatch.mock.calls[0][0].prompts).toEqual(before);
    expect(generateButton().disabled).toBe(true);

    await click(control(before));
    const after = listed();
    expect(changed(before, after)).toBe(true);
    await act(async () => resolveSave());

    // Nothing ran and the builder stays open on the changed list; the stale batch is deleted again.
    expect(onReturn).not.toHaveBeenCalled();
    expect(onClose).not.toHaveBeenCalled();
    expect(deletePromptBatch).toHaveBeenCalledWith("batch-1", "global");
    expect(listed()).toEqual(after);
    expect(builder().querySelector(".prompt-builder-batch-status").textContent)
      .toBe("The list changed while Generate was saving it, so nothing ran. Generate again to run this list.");
    if (!after.length) return;

    // Generate again runs the list as it is now.
    await click(generateButton());
    expect(createPromptBatch).toHaveBeenCalledTimes(2);
    expect(createPromptBatch.mock.calls[1][0].prompts).toEqual(after);
    const submitted = onReturn.mock.calls[0][0].prompts.map((item) => item.prompt);
    expect(submitted).toEqual(after);
    expect(submitted).not.toContain(before[1]);
    expect(onClose).toHaveBeenCalledTimes(1);
  });

  it("an unreturned batch list counts as work for Exit, and Clear list ends it", async () => {
    await renderBuilder({ seed: 10 });
    await click(buttonByText("Batch Roulette"));
    await click(buttonByText("Roll batch"));
    // The build itself has no picks; only the list is unreturned work.
    expect(stepText("subject")).toBe("");
    await click(buttonByText("Exit"));
    expect(appConfirm).toHaveBeenCalledWith(DISCARD_PROMPT_BUILD_CONFIRM);
    expect(onClose).not.toHaveBeenCalled();
    await click(buttonByText("Clear list"));
    expect(listed()).toEqual([]);
    expect(document.activeElement).toBe(buttonByText("Roll batch"));
    appConfirm.mockClear();
    await click(buttonByText("Exit"));
    expect(appConfirm).not.toHaveBeenCalled();
    expect(onClose).toHaveBeenCalledTimes(1);
  });

  it("with a restored session the build alone is not unsaved work, but an unreturned batch list is", async () => {
    localStorage.clear();
    await renderBuilder({ seed: 12, studio: "image" });
    await click(buttonByText("Roulette"));
    const rolled = stepText("subject");
    expect(rolled).not.toBe("");
    // Reopen for the same studio: the session comes back unchanged.
    await act(async () => unmountRoot(root, container));
    ({ root, container } = mountRoot());
    await renderBuilder({ seed: 12, studio: "image" });
    expect(stepText("subject")).toBe(rolled);
    await click(buttonByText("Exit"));
    expect(appConfirm).not.toHaveBeenCalled();
    expect(onClose).toHaveBeenCalledTimes(1);
    onClose.mockClear();
    await click(buttonByText("Batch Roulette"));
    await click(buttonByText("Roll batch"));
    await click(buttonByText("Exit"));
    expect(appConfirm).toHaveBeenCalledWith(DISCARD_PROMPT_BUILD_CONFIRM);
    expect(onClose).not.toHaveBeenCalled();
    localStorage.clear();
  });

  it("turns Generate off with a reason when the studio cannot run a batch", async () => {
    await renderBuilder({ batch: undefined, studioLabel: "Video Studio" });
    await click(buttonByText("Batch Roulette"));
    await click(buttonByText("Roll batch"));
    expect(listed()).toHaveLength(4);
    expect(generateButton().disabled).toBe(true);
    const note = builder().querySelector(`#${generateButton().getAttribute("aria-describedby")}`);
    expect(note.textContent).toBe("Video Studio has no batch mode. Return one prompt at a time with Replace or Append.");
    await act(async () => unmountRoot(root, container));
    ({ root, container } = mountRoot());
    await renderBuilder({ batch: false });
    await click(buttonByText("Batch Roulette"));
    expect(builder().querySelector(".prompt-builder-batch-note").textContent).toMatch(/^Image Studio cannot run a prompt batch in its current mode/);
  });

  it("refuses a count that is empty, zero, fractional or over 100, with the reason linked to the field", async () => {
    await renderBuilder();
    await click(buttonByText("Batch Roulette"));
    const input = () => builder().querySelector("#prompt-builder-batch-count");
    const reason = () => builder().querySelector("#prompt-builder-batch-count-error")?.textContent ?? null;
    expect(input().getAttribute("aria-invalid")).toBe("false");
    expect(reason()).toBeNull();
    for (const [typed, message] of [
      ["", "Enter how many prompts to roll."],
      ["0", "Enter a whole number from 1 to 100."],
      ["2.5", "Enter a whole number from 1 to 100."],
      ["250", "Batch Roulette rolls at most 100 prompts at a time."],
    ]) {
      await setCount(typed);
      expect(input().getAttribute("aria-invalid")).toBe("true");
      expect(input().getAttribute("aria-describedby").split(" ")).toContain("prompt-builder-batch-count-error");
      expect(reason()).toBe(message);
      expect(buttonByText("Roll batch").disabled).toBe(true);
      expect(buttonByText("Roll batch").getAttribute("aria-describedby")).toBe("prompt-builder-batch-count-error");
    }
    await setCount("100");
    expect(input().getAttribute("aria-invalid")).toBe("false");
    await click(buttonByText("Roll batch"));
    expect(listed()).toHaveLength(100);
  });

  it("says Generate replaces the studio's batch list, and asks first when that list has unsaved changes", async () => {
    await renderBuilder({ seed: 13, batchText: "a fox\na crane", promptBatches: [{ id: "kept", prompts: ["a fox", "a heron"] }] });
    await pinnedCharacter();
    await click(buttonByText("Roll batch"));
    const note = builder().querySelector("#prompt-builder-batch-replaces-note");
    expect(note.textContent).toBe("Generate replaces Image Studio's current batch list with these prompts and runs them.");
    expect(generateButton().getAttribute("aria-describedby")).toContain("prompt-builder-batch-replaces-note");
    // Declining keeps the builder and saves nothing.
    await click(generateButton());
    expect(appConfirm).toHaveBeenCalledWith(REPLACE_UNSAVED_BATCH_CONFIRM);
    expect(createPromptBatch).not.toHaveBeenCalled();
    expect(onReturn).not.toHaveBeenCalled();
    // Confirming replaces it.
    appConfirm.mockImplementation(() => Promise.resolve(true));
    await click(generateButton());
    expect(createPromptBatch).toHaveBeenCalledTimes(1);
    expect(onReturn).toHaveBeenCalledTimes(1);
  });

  it("does not ask when the studio's batch list matches a saved batch", async () => {
    await renderBuilder({ seed: 14, batchText: "a fox\na heron", promptBatches: [{ id: "kept", prompts: ["a fox", "a heron"] }] });
    await pinnedCharacter();
    await click(buttonByText("Roll batch"));
    await click(generateButton());
    expect(appConfirm).not.toHaveBeenCalled();
    expect(onReturn).toHaveBeenCalledTimes(1);
  });

  it("warns on each entry longer than the target model's limit, and only on those", async () => {
    await renderBuilder({ seed: 21, model: { id: "short", name: "Short", type: "image", image: {} } });
    await pinnedCharacter();
    await click(buttonByText("Roll batch"));
    const warnings = () => [...builder().querySelectorAll(".prompt-builder-batch-list li")]
      .map((item) => item.querySelector(".prompt-builder-batch-over")?.textContent ?? null);
    // Rolled prompts from the shipped catalog stay under 4,000 characters.
    expect(warnings()).toEqual([null, null, null, null]);
    // A hand-written Pose past the limit puts every entry over it.
    const pose = builder().querySelector("#prompt-builder-text-pose");
    const setter = Object.getOwnPropertyDescriptor(window.HTMLTextAreaElement.prototype, "value").set;
    await act(async () => {
      setter.call(pose, `standing ${"very ".repeat(900)}still`);
      pose.dispatchEvent(new Event("input", { bubbles: true }));
    });
    await click(buttonByText("Roll batch"));
    for (const warning of warnings()) {
      expect(warning).toMatch(/^ ?[\d,]+ characters, over the model's limit of 4,000: Image Studio cuts the end off\./);
    }
  });

  it("turns Generate off with the studio's reason while a batch runs or no project is open", async () => {
    await renderBuilder({ app: { backgroundImageBatch: { batchRun: { submitting: true } } } });
    await click(buttonByText("Batch Roulette"));
    await click(buttonByText("Roll batch"));
    expect(generateButton().disabled).toBe(true);
    expect(builder().querySelector("#prompt-builder-batch-generate-note").textContent).toMatch(/^Image Studio is still running a batch\./);
    await act(async () => unmountRoot(root, container));
    ({ root, container } = mountRoot());
    await renderBuilder({ app: { activeProject: null } });
    await click(buttonByText("Batch Roulette"));
    await click(buttonByText("Roll batch"));
    expect(generateButton().disabled).toBe(true);
    expect(builder().querySelector("#prompt-builder-batch-generate-note").textContent).toBe("Image Studio has no project open. Open a project to generate.");
  });

  it("SW-7479: a studio with no prompt-batch list gets the list without a saved batch or a list note", async () => {
    await renderBuilder({ studio: "video", studioLabel: "Video Studio", batchList: false, batchText: "unsaved list" });
    await click(buttonByText("Batch Roulette"));
    await click(buttonByText("Roll batch"));
    const prompts = listed();
    expect(builder().querySelector("#prompt-builder-batch-replaces-note")).toBeNull();
    await click(generateButton());
    expect(appConfirm).not.toHaveBeenCalled();
    expect(createPromptBatch).not.toHaveBeenCalled();
    expect(onReturn).toHaveBeenCalledWith({
      mode: PROMPT_BUILDER_BATCH,
      prompts: prompts.map((prompt) => ({ prompt, negativePrompt: "" })),
      negative: "",
    });
  });

  it("SW-7479: Generate reads the running batch of the launch's own studio", async () => {
    const running = { batchRun: { submitting: true } };
    await renderBuilder({ studio: "video", studioLabel: "Video Studio", batchList: false, app: { backgroundImageBatch: running } });
    await click(buttonByText("Batch Roulette"));
    await click(buttonByText("Roll batch"));
    expect(generateButton().disabled).toBe(false);
    for (const [studio, studioLabel, key, shell] of [["video", "Video Studio", "backgroundVideoBatch"], ["character", "Character Studio", "backgroundCharacterBatch"], ["image", "Image Studio", "backgroundSimpleImageBatch", "simple"]]) {
      await act(async () => unmountRoot(root, container));
      ({ root, container } = mountRoot());
      await renderBuilder({ studio, studioLabel, shell, batchList: false, app: { [key]: running } });
      await click(buttonByText("Batch Roulette"));
      await click(buttonByText("Roll batch"));
      expect(generateButton().disabled).toBe(true);
      expect(builder().querySelector("#prompt-builder-batch-generate-note").textContent).toMatch(new RegExp(`^${studioLabel} is still running a batch\\.`));
    }
  });

  it("SW-7479: a studio that cannot run a batch now says why, without describing Advanced Image Studio", async () => {
    await renderBuilder({ studio: "image", shell: "simple", batch: false, batchList: false, batchReason: "MOSS edit runs its own prompt list." });
    await click(buttonByText("Batch Roulette"));
    await click(buttonByText("Roll batch"));
    expect(generateButton().disabled).toBe(true);
    const note = builder().querySelector("#prompt-builder-batch-generate-note").textContent;
    expect(note).toBe("Image Studio cannot run a prompt batch now: MOSS edit runs its own prompt list.");
    expect(note).not.toMatch(/Edit batch|dataset/);
  });
});
