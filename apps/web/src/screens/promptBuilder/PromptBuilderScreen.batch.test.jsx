import React, { act } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { appConfirm } from "../../appConfirm.jsx";
import { AppStaticContext } from "../../context/AppContext.js";
import { click, mountRoot, unmountRoot } from "../../testUtils/dom.js";
import { PROMPT_BUILDER_BATCH } from "./batchRoulette.js";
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

afterEach(() => {
  unmountRoot(root, container);
  vi.clearAllMocks();
});

async function renderBuilder({ seed = 1, studioLabel = "Image Studio", ...options } = {}) {
  const batch = "batch" in options ? options.batch : true;
  await act(async () => {
    root.render(
      <AppStaticContext.Provider value={{ registerLeaveGuard: () => () => {}, createPromptBatch }}>
        <PromptBuilderScreen launch={{ studioLabel, onReturn, batch }} onClose={onClose} rng={createRng(seed)} />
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
    expect(builder().querySelector(".prompt-builder-batch-duplicates").textContent).toContain("2 of 3 prompts repeat an earlier one");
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
      prompts: prompts.map((prompt) => ({ prompt })),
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
    expect(onReturn.mock.calls[2][0].prompts).toEqual(listed().map((prompt) => ({ prompt })));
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

  it("turns Generate off with a reason when the studio cannot run a batch", async () => {
    await renderBuilder({ batch: undefined, studioLabel: "Video Studio" });
    await click(buttonByText("Batch Roulette"));
    await click(buttonByText("Roll batch"));
    expect(listed()).toHaveLength(4);
    expect(generateButton().disabled).toBe(true);
    const note = builder().querySelector(`#${generateButton().getAttribute("aria-describedby")}`);
    expect(note.textContent).toBe("Video Studio has no batch mode yet. Return one prompt at a time with Replace or Append.");
    await act(async () => unmountRoot(root, container));
    ({ root, container } = mountRoot());
    await renderBuilder({ batch: false });
    await click(buttonByText("Batch Roulette"));
    expect(builder().querySelector(".prompt-builder-batch-note").textContent).toMatch(/^Image Studio cannot run a prompt batch in its current mode/);
  });

  it("rolls only a whole count from 1 to 100", async () => {
    await renderBuilder();
    await click(buttonByText("Batch Roulette"));
    await setCount("0");
    expect(buttonByText("Roll batch").disabled).toBe(true);
    await setCount("250");
    await click(buttonByText("Roll batch"));
    expect(listed()).toHaveLength(100);
  });
});
