import React, { act } from "react";
import { createRoot } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it } from "vitest";

import { IrisTrainingOptions } from "./IrisTrainingOptions.jsx";
import { IrisTaskOptions } from "./IrisTaskOptions.jsx";

// SW-7507: an Iris toggle the request leaves unset runs at the trainer's default, so the control
// must show that default, not unchecked; and the tooltips must say what the trainer does.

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

const labelFor = (text) =>
  [...container.querySelectorAll("label")].find((node) => node.textContent.trim().startsWith(text)) ?? null;
const checkbox = (text) => labelFor(text)?.querySelector('input[type="checkbox"]') ?? null;

async function render(node) {
  await act(async () => root.render(node));
}

describe("Iris 3B generation options (SW-7507)", () => {
  const props = (iris) => ({
    configDraft: { iris, networkType: "lora", optimizer: "adamw" },
    configValidity: {},
    updateConfigDraft: () => {},
  });

  it("shows an unset toggle at the trainer default", async () => {
    // Mutation that reds this: the checkbox value back to `iris[key] === true`.
    await render(<IrisTrainingOptions {...props({})} />);
    expect(checkbox("EMA of the trained weights").checked).toBe(true);
    expect(checkbox("Use Iris' seven built-in validation prompts").checked).toBe(false);
    await render(<IrisTrainingOptions {...props({ ema_enabled: false })} />);
    expect(checkbox("EMA of the trained weights").checked).toBe(false);
  });

  it("describes the caption dropout draw and the NaN tolerance count as the trainer runs them", async () => {
    // Mutation that reds this: either old tooltip ("training a step…", "Consecutive…").
    await render(<IrisTrainingOptions {...props({})} />);
    const dropout = labelFor("Caption dropout").title;
    expect(dropout).toContain("each image in a batch");
    expect(dropout).not.toContain("training a step");
    const nan = labelFor("NaN-loss tolerance").title;
    expect(nan).toContain("gradient norms");
    expect(nan).toContain("never resets");
    expect(nan).not.toMatch(/consecutive non-finite/i);
  });
});

describe("Iris 3B depth and restoration options (SW-7507)", () => {
  const props = (objective, irisTask, extra = {}) => ({
    objective,
    configDraft: { irisTask, ...extra },
    configValidity: {},
    updateConfigDraft: () => {},
  });

  it("shows depth's unset toggles at the depth trainer's defaults", async () => {
    // Mutation that reds this: the task checkbox value back to `bag[key] === true` (Muon Nesterov
    // reads unchecked while the trainer runs it on).
    await render(<IrisTaskOptions {...props("depth", {}, { optimizer: "muon", networkType: "full" })} />);
    expect(checkbox("Muon Nesterov").checked).toBe(true);
    expect(checkbox("EMA").checked).toBe(false);
    expect(checkbox("Clip the target to the percentiles").checked).toBe(false);
    await render(<IrisTaskOptions {...props("depth", { muon_nesterov: false }, { optimizer: "muon", networkType: "full" })} />);
    expect(checkbox("Muon Nesterov").checked).toBe(false);
  });

  it("shows restoration's unset EMA on and offers the adapter init only to a LoRA", async () => {
    // Mutations that red this: the checkbox value back to `bag[key] === true`; `lora_init` back in
    // play for every adapter.
    await render(<IrisTaskOptions {...props("restoration", {}, { networkType: "full" })} />);
    expect(checkbox("EMA").checked).toBe(true);
    expect(labelFor("Adapter init")).toBeNull();
    await render(<IrisTaskOptions {...props("restoration", {}, { networkType: "lokr" })} />);
    expect(labelFor("Adapter init")).toBeNull();
    await render(<IrisTaskOptions {...props("restoration", {}, { networkType: "lora" })} />);
    expect(labelFor("Adapter init")).not.toBeNull();
  });
});
