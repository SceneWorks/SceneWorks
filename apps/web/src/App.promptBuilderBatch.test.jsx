import React, { act } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { App } from "./App.jsx";
import { resetAccessTokenForTests } from "./accessToken.js";
import { FakeEventSource, response, settle } from "./main.testSupport.jsx";
import { click, mountRoot, unmountRoot } from "./testUtils/dom.js";
import { writeWorkflowEmbedNoticeSeen } from "./workflowEmbed.js";

// SW-7478: Batch Roulette end to end through the real App, the real builder and the real Advanced
// Image Studio, with the HTTP API stubbed: Generate saves the prompts as a prompt batch and Image
// Studio queues one image job per prompt through its batch runner. No model runs.
let root;
let container;
let savedBatches;
let imageJobs;

const VIDEO_LIMITS = { durations: [4, 6, 8], fps: [24, 25, 30], resolutions: ["768x512", "1280x720"] };
const MODELS = [
  { id: "z_image_turbo", name: "Z-Image", type: "image", family: "z-image" },
  { id: "wan_t2v", name: "Wan T2V", type: "video", capabilities: ["text_to_video", "image_to_video"], limits: VIDEO_LIMITS, recommended: true },
];

beforeEach(() => {
  globalThis.IS_REACT_ACT_ENVIRONMENT = true;
  ({ root, container } = mountRoot());
  localStorage.clear();
  resetAccessTokenForTests();
  window.innerWidth = 1440;
  writeWorkflowEmbedNoticeSeen(true);
  FakeEventSource.instances = [];
  window.EventSource = FakeEventSource;
  savedBatches = [];
  imageJobs = [];
  vi.stubGlobal("fetch", vi.fn(async (url, options = {}) => {
    const path = new URL(url).pathname;
    if (path.endsWith("/health")) return response({ status: "ok" });
    if (path.endsWith("/access")) return response({ authRequired: false });
    if (path.endsWith("/projects")) return response([{ id: "project-1", name: "Noir" }]);
    if (path.endsWith("/ui-preferences")) return response({ simpleUi: false });
    if (path.endsWith("/jobs/events/ticket")) return response({ ticket: "ticket" });
    if (path.endsWith("/models")) return response(MODELS);
    if (path.endsWith("/prompt-batches") && options.method === "POST") {
      const batch = { id: `batch-${savedBatches.length + 1}`, ...JSON.parse(options.body) };
      savedBatches.push(batch);
      return response(batch);
    }
    if (path.endsWith("/image/jobs") && options.method === "POST") {
      const payload = JSON.parse(options.body);
      imageJobs.push(payload);
      return response({ id: `job-${imageJobs.length}`, type: "image_generate", status: "queued", createdAt: new Date(Date.UTC(2026, 11, 9, 10, 0, imageJobs.length)).toISOString(), payload });
    }
    return response([]);
  }));
});

afterEach(() => {
  resetAccessTokenForTests();
  unmountRoot(root, container);
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

const builder = () => document.querySelector('.prompt-builder[role="dialog"]');
const buttonByText = (scope, text) => [...scope.querySelectorAll("button")].find((button) => button.textContent.trim() === text);
const listed = () => [...builder().querySelectorAll(".prompt-builder-batch-list .prompt-builder-batch-prompt")].map((item) => item.textContent);
const generateButton = () => [...builder().querySelectorAll(".prompt-builder-batch button")].find((button) => button.textContent.startsWith("Generate"));
const batchToggle = () => container.querySelector(".batch-toggle");

async function navigate(label) {
  await click([...container.querySelectorAll(".nav-item")].find((button) => button.textContent === label));
  await settle({ lazy: true });
}

async function openBuilder(button) {
  expect(button).toBeTruthy();
  await click(button);
  await settle({ lazy: true });
  expect(builder()).not.toBeNull();
}

// Roulette once, pin the Subject step, and roll a batch of four. The Style step is pinned empty
// first: style phrases are long, and a prompt past the model's limit is shortened by the studio's
// request builder (existing behaviour), which would hide whether each job got its own entry.
async function rollFour() {
  await click(builder().querySelector('button[aria-label="Pin Style step"]'));
  await click(buttonByText(builder(), "Roulette"));
  await click(builder().querySelector('button[aria-label="Pin Subject step"]'));
  await click(buttonByText(builder(), "Batch Roulette"));
  await click(buttonByText(builder(), "Roll batch"));
  const prompts = listed();
  expect(prompts).toHaveLength(4);
  expect(new Set(prompts).size).toBe(4);
  return prompts;
}

describe("Batch Roulette end to end (SW-7478)", () => {
  it("from Image Studio's Batch mode: Generate saves the prompt batch and queues one job per prompt", async () => {
    await act(async () => root.render(<App />));
    await settle();
    await navigate("Image");
    await click(batchToggle());
    expect(batchToggle().getAttribute("aria-pressed")).toBe("true");
    // AC3: the builder button shows in Batch mode.
    await openBuilder(container.querySelector('button[data-tool="promptBuilder"]'));
    const prompts = await rollFour();
    await click(generateButton());
    await settle({ lazy: true });

    expect(builder()).toBeNull();
    expect(savedBatches).toHaveLength(1);
    expect(savedBatches[0]).toMatchObject({ scope: "global", prompts });
    expect(container.querySelector('textarea[aria-label="Batch prompts"]').value).toBe(prompts.join("\n"));
    await vi.waitFor(() => expect(imageJobs).toHaveLength(4));
    // Each job is its own prompt, with the studio's current model.
    expect(imageJobs.map((job) => job.prompt)).toEqual(prompts);
    expect(imageJobs.every((job) => job.model === "z_image_turbo")).toBe(true);
  });

  it("from the main navigation: Image Studio opens with the batch running", async () => {
    await act(async () => root.render(<App />));
    await settle();
    await click([...container.querySelectorAll(".nav-item")].find((button) => button.textContent === "Prompt Builder"));
    await settle({ lazy: true });
    const picker = document.querySelector(".prompt-builder-target[role='dialog']");
    await click(buttonByText(picker, "Open Prompt Builder"));
    await settle({ lazy: true });
    const prompts = await rollFour();
    await click(generateButton());
    await settle({ lazy: true });

    expect(builder()).toBeNull();
    expect(container.querySelector(".image-studio")).not.toBeNull();
    expect(batchToggle().getAttribute("aria-pressed")).toBe("true");
    await vi.waitFor(() => expect(imageJobs).toHaveLength(4));
    expect(imageJobs.map((job) => job.prompt)).toEqual(prompts);
  });

  it("from Video Studio: Generate is off with its reason, and nothing is saved", async () => {
    await act(async () => root.render(<App />));
    await settle();
    await navigate("Video");
    await openBuilder(container.querySelector('.video-studio button[data-tool="promptBuilder"]'));
    await rollFour();
    expect(generateButton().disabled).toBe(true);
    expect(builder().querySelector(".prompt-builder-batch-note").textContent).toMatch(/^Video Studio has no batch mode yet/);
    expect(savedBatches).toEqual([]);
  });
});
