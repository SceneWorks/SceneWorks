import React, { act } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { appConfirm } from "../../appConfirm.jsx";
import { AppStaticContext } from "../../context/AppContext.js";
import { click, mountRoot, unmountRoot } from "../../testUtils/dom.js";
import { PROMPT_BUILDER_CATALOG } from "./catalog.js";
import { DISCARD_PROMPT_BUILD_CONFIRM, PromptBuilderScreen, UNPIN_EDITED_STEP_CONFIRM } from "./PromptBuilderScreen.jsx";
import { createRng } from "./roulette.js";

// SW-7476: Roulette, pins, Roll / Pinned / Off and roll history, driven through the real screen with
// a seeded random source.
vi.mock("../../appConfirm.jsx", () => {
  const appConfirm = vi.fn(() => Promise.resolve(false));
  return { appConfirm, useConfirm: () => appConfirm, ConfirmHost: () => null };
});

let root;
let container;
let onClose;

beforeEach(() => {
  globalThis.IS_REACT_ACT_ENVIRONMENT = true;
  // Each test starts without a stored session (SW-7477 restores the last build per studio).
  localStorage.clear();
  ({ root, container } = mountRoot());
  onClose = vi.fn();
  appConfirm.mockReset();
  appConfirm.mockImplementation(() => Promise.resolve(false));
});

afterEach(async () => {
  await unmountRoot(root, container);
  vi.clearAllMocks();
});

async function renderBuilder(seed = 1) {
  await act(async () => {
    root.render(
      <AppStaticContext.Provider value={{ registerLeaveGuard: () => () => {} }}>
        <PromptBuilderScreen launch={{ studioLabel: "Image Studio", onReturn: vi.fn() }} onClose={onClose} rng={createRng(seed)} />
      </AppStaticContext.Provider>,
    );
  });
}

const builder = () => document.querySelector('.prompt-builder[role="dialog"]');
const byLabel = (label) => builder().querySelector(`button[aria-label="${label}"]`);
const buttonByText = (text) => [...builder().querySelectorAll("button")].find((button) => button.textContent.trim() === text);
const stepTextBox = (stepId) => builder().querySelector(`#prompt-builder-text-${stepId}`);
const allStepTexts = () => Object.fromEntries(PROMPT_BUILDER_CATALOG.steps.map((step) => [step.id, stepTextBox(step.id).value]));
const rollStatus = () => builder().querySelector(".prompt-builder-roll-status");
const position = () => builder().querySelector(".prompt-builder-roll-position").textContent;
const showStep = (title) => click([...builder().querySelectorAll('[role="tab"]')].find((tab) => tab.textContent.includes(title)));

async function typeInto(textarea, value) {
  const setter = Object.getOwnPropertyDescriptor(window.HTMLTextAreaElement.prototype, "value").set;
  await act(async () => {
    setter.call(textarea, value);
    textarea.dispatchEvent(new Event("input", { bubbles: true }));
  });
}

describe("Prompt Builder Roulette (SW-7476)", () => {
  it("AC1: rolls fill the build and announce it; pinned Subject and Environment keep their text while another step varies", async () => {
    await renderBuilder(7);
    expect(rollStatus().getAttribute("role")).toBe("status");
    expect(rollStatus().textContent).toBe("");
    expect(position()).toBe("No rolls yet");
    await click(buttonByText("Roulette"));
    expect(rollStatus().textContent).toMatch(/^Roll 1: rolled \d+ picks/);
    expect(position()).toBe("Roll 1 of 1");
    const first = allStepTexts();
    expect(first.subject).not.toBe("");
    expect(first.environment).not.toBe("");

    await click(byLabel("Pin Subject step"));
    await click(byLabel("Pin Environment step"));
    expect(byLabel("Pin Subject step").getAttribute("aria-pressed")).toBe("true");
    expect(byLabel("Pin Environment step").getAttribute("aria-pressed")).toBe("true");
    await showStep("Clothing");
    await click(byLabel("Jewelry: Off"));
    expect(byLabel("Jewelry: Off").getAttribute("aria-pressed")).toBe("true");

    const others = new Set();
    for (let roll = 2; roll <= 6; roll += 1) {
      await click(buttonByText("Roulette"));
      expect(rollStatus().textContent).toMatch(new RegExp(`^Roll ${roll}: `));
      const texts = allStepTexts();
      expect(texts.subject).toBe(first.subject);
      expect(texts.environment).toBe(first.environment);
      others.add(`${texts.clothing}|${texts.style}|${texts["camera-light"]}`);
    }
    expect(others.size).toBeGreaterThan(1);
    // Jewelry is Off: none of its tiles is picked after the rolls.
    const jewelryGroup = [...builder().querySelectorAll('.prompt-builder-tiles[role="group"]')]
      .find((group) => builder().querySelector(`#${group.getAttribute("aria-labelledby")}`).textContent === "Jewelry");
    expect(jewelryGroup.querySelectorAll('.prompt-builder-tile[aria-pressed="true"]')).toHaveLength(0);
    // Rolled picks are unreturned work: Exit asks before discarding them.
    await click(buttonByText("Exit"));
    expect(appConfirm).toHaveBeenCalledWith(DISCARD_PROMPT_BUILD_CONFIRM);
    expect(onClose).not.toHaveBeenCalled();
  });

  it("AC1: a hand-edited step stays as typed through rolls and counts as pinned until unpinned with confirmation", async () => {
    await renderBuilder(3);
    await typeInto(stepTextBox("pose"), "balancing on one leg");
    expect(byLabel("Pin Pose step").getAttribute("aria-pressed")).toBe("true");
    // Each Roll/Pinned/Off button on the edited step is described by its "kept as typed" note.
    await showStep("Pose");
    const poseStates = [...builder().querySelectorAll('.prompt-builder-category-state[role="group"] button')];
    expect(poseStates.length).toBeGreaterThan(0);
    for (const button of poseStates) {
      const note = document.getElementById(button.getAttribute("aria-describedby"));
      expect(note?.textContent).toBe("Edited step: kept as typed");
    }
    for (let roll = 0; roll < 3; roll += 1) {
      await click(buttonByText("Roulette"));
      expect(stepTextBox("pose").value).toBe("balancing on one leg");
    }
    // Unpinning an edited step asks first; declining keeps the text and the pin.
    await click(byLabel("Pin Pose step"));
    expect(appConfirm).toHaveBeenCalledWith(UNPIN_EDITED_STEP_CONFIRM);
    expect(stepTextBox("pose").value).toBe("balancing on one leg");
    expect(byLabel("Pin Pose step").getAttribute("aria-pressed")).toBe("true");
    appConfirm.mockImplementation(() => Promise.resolve(true));
    await click(byLabel("Pin Pose step"));
    expect(byLabel("Pin Pose step").getAttribute("aria-pressed")).toBe("false");
    expect(builder().querySelector(".prompt-builder-step-text .prompt-builder-edited")).toBeNull();
  });

  it("AC3: Previous and Next roll restore earlier rolls' text without changing pins, states or edits", async () => {
    await renderBuilder(11);
    await showStep("Camera and light");
    await click(byLabel("Film: Off"));
    const before = allStepTexts();
    const rolls = [];
    await click(buttonByText("Roulette"));
    rolls.push(allStepTexts());
    await click(byLabel("Pin Environment step"));
    await typeInto(stepTextBox("pose"), "my own pose");
    for (let roll = 0; roll < 2; roll += 1) {
      await click(buttonByText("Roulette"));
      rolls.push(allStepTexts());
    }
    expect(position()).toBe("Roll 3 of 3");
    // Every step pin, the variant pin and the shown categories' Roll / Pinned / Off buttons.
    const pressed = () => [...builder().querySelectorAll("button[aria-pressed]")]
      .filter((button) => /^Pin .* step$|^Pin subject variant$|: (Roll|Pinned|Off)$/.test(button.getAttribute("aria-label") ?? ""))
      .map((button) => `${button.getAttribute("aria-label")}=${button.getAttribute("aria-pressed")}`);
    const settings = pressed();
    expect(settings).toEqual(expect.arrayContaining(["Pin Environment step=true", "Pin Pose step=true", "Film: Off=true", "Pin subject variant=false"]));
    expect(settings.length).toBe(PROMPT_BUILDER_CATALOG.steps.length + 1 + 3 * PROMPT_BUILDER_CATALOG.stepById.get("camera-light").categories.length);
    const nextRoll = byLabel("Next roll");
    expect(nextRoll.getAttribute("aria-disabled")).toBe("true");

    await click(byLabel("Previous roll"));
    expect(position()).toBe("Roll 2 of 3");
    expect(rollStatus().textContent).toBe("Showing roll 2 of 3.");
    expect(allStepTexts()).toEqual(rolls[1]);
    expect(pressed()).toEqual(settings);
    await click(byLabel("Previous roll"));
    expect(position()).toBe("Roll 1 of 3");
    // Roll 1 came before the pose edit; the edit is not history, so it stays.
    expect(allStepTexts()).toEqual({ ...rolls[0], pose: "my own pose" });
    await click(byLabel("Previous roll"));
    expect(position()).toBe("Your picks");
    expect(rollStatus().textContent).toBe("Showing your own picks.");
    expect(allStepTexts()).toEqual({ ...before, environment: rolls[0].environment, pose: "my own pose" });
    // At the start Previous stays focusable and does nothing.
    const previous = byLabel("Previous roll");
    expect(previous.getAttribute("aria-disabled")).toBe("true");
    previous.focus();
    await click(previous);
    expect(document.activeElement).toBe(previous);
    expect(position()).toBe("Your picks");

    await click(byLabel("Next roll"));
    await click(byLabel("Next roll"));
    await click(byLabel("Next roll"));
    expect(position()).toBe("Roll 3 of 3");
    expect(allStepTexts()).toEqual(rolls[2]);
    expect(pressed()).toEqual(settings);
  });

  it("AC3: hand picks made after Previous survive Next and come back on Previous", async () => {
    await renderBuilder(21);
    await click(byLabel("Pin subject variant"));
    const rolls = [];
    for (let roll = 0; roll < 3; roll += 1) {
      await click(buttonByText("Roulette"));
      rolls.push(allStepTexts());
    }
    await click(byLabel("Previous roll"));
    expect(allStepTexts()).toEqual(rolls[1]);
    await showStep("Environment");
    const unpicked = builder().querySelector('.prompt-builder-tile[aria-pressed="false"]');
    await click(unpicked);
    const handPicked = allStepTexts();
    expect(handPicked).not.toEqual(rolls[1]);
    await click(byLabel("Next roll"));
    expect(position()).toBe("Roll 3 of 3");
    expect(allStepTexts()).toEqual(rolls[2]);
    await click(byLabel("Previous roll"));
    expect(position()).toBe("Your picks");
    expect(allStepTexts()).toEqual(handPicked);
    await click(byLabel("Previous roll"));
    expect(position()).toBe("Roll 2 of 3");
    expect(allStepTexts()).toEqual(rolls[1]);
  });

  it("AC3: Previous leaves out and announces a restored pick that a pick pinned since excludes", async () => {
    await renderBuilder(4);
    await click(byLabel("Pin subject variant"));
    await click(buttonByText("Roulette"));
    const hairColour = (picked) => [...builder().querySelectorAll(".prompt-builder-category")]
      .find((section) => section.querySelector("h3").textContent === "Hair colour")
      .querySelector(`.prompt-builder-tile[aria-pressed="${picked}"]`);
    const rolledColour = hairColour(true).textContent.trim();
    await click(buttonByText("Roulette"));
    const shaved = [...builder().querySelectorAll(".prompt-builder-tile")].find((tile) => tile.textContent.trim() === "Shaved head");
    if (shaved.getAttribute("aria-pressed") !== "true") await click(shaved);
    await click(byLabel("Pin Shaved head in Hair"));
    // The shaved head is a hand pick on roll 2: Previous first returns to roll 2, then to roll 1.
    await click(byLabel("Previous roll"));
    expect(position()).toBe("Roll 2 of 2");
    await click(byLabel("Previous roll"));
    expect(position()).toBe("Roll 1 of 2");
    expect(hairColour(true)).toBeNull();
    expect(rollStatus().textContent).toBe(`Showing roll 1 of 2; left out 1 pick that your pinned picks exclude (Hair colour: ${rolledColour}).`);
    expect(builder().querySelector(".prompt-builder-conflict")).toBeNull();
  });

  it("E25: category states, tile pins, step pins and the variant pin are named, keyboard buttons that expose their state", async () => {
    await renderBuilder(5);
    const groups = [...builder().querySelectorAll('.prompt-builder-category-state[role="group"]')];
    expect(groups.length).toBe(PROMPT_BUILDER_CATALOG.stepById.get("subject").categories.length);
    for (const group of groups) {
      const title = group.getAttribute("aria-label").replace(/^Roulette for /, "");
      const buttons = [...group.querySelectorAll("button")];
      expect(buttons.map((button) => button.getAttribute("aria-label"))).toEqual([`${title}: Roll`, `${title}: Pinned`, `${title}: Off`]);
      expect(buttons.map((button) => button.getAttribute("aria-pressed"))).toEqual(["true", "false", "false"]);
      expect(buttons.every((button) => button.tagName === "BUTTON" && button.type === "button")).toBe(true);
    }
    const [category] = PROMPT_BUILDER_CATALOG.stepById.get("subject").categories;
    await click(byLabel(`${category.title}: Pinned`));
    expect(byLabel(`${category.title}: Pinned`).getAttribute("aria-pressed")).toBe("true");
    expect(byLabel(`${category.title}: Roll`).getAttribute("aria-pressed")).toBe("false");

    // A tile's pin appears once the tile is picked, names the option and its category, and is not
    // nested in the tile.
    const tile = builder().querySelector(".prompt-builder-tile");
    const title = tile.querySelector(".prompt-builder-tile-title").textContent;
    const pinLabel = `Pin ${title} in ${category.title}`;
    expect(byLabel(pinLabel)).toBeNull();
    await click(tile);
    const pin = byLabel(pinLabel);
    expect(pin.getAttribute("aria-pressed")).toBe("false");
    expect(tile.contains(pin)).toBe(false);
    await click(pin);
    expect(byLabel(pinLabel).getAttribute("aria-pressed")).toBe("true");
    // Unpicking the tile takes its pin away.
    await click(tile);
    expect(byLabel(pinLabel)).toBeNull();
    // "Golden hour" exists in two categories; each pin names its own.
    await showStep("Environment");
    const timeTile = [...builder().querySelectorAll(".prompt-builder-tile")].find((node) => node.textContent.trim() === "Golden hour");
    await click(timeTile);
    expect(byLabel("Pin Golden hour in Time of day")).not.toBeNull();
    await showStep("Subject");

    for (const step of PROMPT_BUILDER_CATALOG.steps) {
      expect(byLabel(`Pin ${step.title} step`).getAttribute("aria-pressed")).toBe("false");
    }
    const variantPin = byLabel("Pin subject variant");
    expect(variantPin.getAttribute("aria-pressed")).toBe("false");
    await click(variantPin);
    expect(byLabel("Pin subject variant").getAttribute("aria-pressed")).toBe("true");
    const pressedVariant = () => builder().querySelector('.prompt-builder-variants button[aria-pressed="true"]').textContent;
    const variant = pressedVariant();
    for (let roll = 0; roll < 5; roll += 1) {
      await click(buttonByText("Roulette"));
      expect(pressedVariant()).toBe(variant);
    }
  });
});
