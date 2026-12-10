import React, { act } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { App } from "./App.jsx";
import { resetAccessTokenForTests } from "./accessToken.js";
import { changeField, FakeEventSource, response, settle } from "./main.testSupport.jsx";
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
  { id: "flux_klein", name: "FLUX Klein", type: "image", family: "flux" },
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
    if (path.endsWith("/prompt-batches")) return response(savedBatches);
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

  it("from the main navigation with another model: the batch runs with that model's defaults, not the old model's", async () => {
    // Image Studio was left on Z-Image with a hand-set step count; a model switch resets it.
    localStorage.setItem("sceneworks-studio-image-project-1", JSON.stringify({ model: "z_image_turbo", steps: "37" }));
    await act(async () => root.render(<App />));
    await settle();
    await navigate("Image");
    await click([...container.querySelectorAll(".nav-item")].find((button) => button.textContent === "Prompt Builder"));
    await settle({ lazy: true });
    const picker = document.querySelector(".prompt-builder-target[role='dialog']");
    const select = picker.querySelector("select");
    await changeField(select, "flux_klein");
    await click(buttonByText(picker, "Open Prompt Builder"));
    await settle({ lazy: true });
    const prompts = await rollFour();
    await click(generateButton());
    await settle({ lazy: true });

    await vi.waitFor(() => expect(imageJobs).toHaveLength(4));
    expect(imageJobs.map((job) => job.prompt)).toEqual(prompts);
    for (const job of imageJobs) {
      expect(job.model).toBe("flux_klein");
      // Z-Image's step override is gone: the model change reset it before the batch was built.
      expect(job.steps ?? job.advanced?.steps).not.toBe(37);
      expect(JSON.stringify(job)).not.toContain('"steps":37');
    }
  });

  it("from the main navigation while a batch is running: Generate is off with its reason", async () => {
    await act(async () => root.render(<App />));
    await settle();
    await navigate("Image");
    await click(batchToggle());
    // A batch over the render cap waits for confirmation; confirm it so it is queueing. The job API
    // never answers, so the batch stays submitting.
    let release;
    const hold = new Promise((resolve) => { release = resolve; });
    const fallback = globalThis.fetch.getMockImplementation();
    globalThis.fetch.mockImplementation(async (url, options = {}) => {
      if (new URL(url).pathname.endsWith("/image/jobs") && options.method === "POST") await hold;
      return fallback(url, options);
    });
    const batchText = container.querySelector('textarea[aria-label="Batch prompts"]');
    const setter = Object.getOwnPropertyDescriptor(window.HTMLTextAreaElement.prototype, "value").set;
    await act(async () => {
      setter.call(batchText, "a fox\na heron");
      batchText.dispatchEvent(new Event("input", { bubbles: true }));
    });
    await click([...container.querySelectorAll("button")].find((button) => button.textContent.includes("Run batch")));
    await settle();
    await click([...container.querySelectorAll(".nav-item")].find((button) => button.textContent === "Prompt Builder"));
    await settle({ lazy: true });
    await click(buttonByText(document.querySelector(".prompt-builder-target[role='dialog']"), "Open Prompt Builder"));
    await settle({ lazy: true });
    await rollFour();
    expect(generateButton().disabled).toBe(true);
    expect(builder().querySelector("#prompt-builder-batch-generate-note").textContent).toMatch(/^Image Studio is still running a batch/);
    expect(savedBatches).toEqual([]);
    release();
  });

  it("Generate in a builder opened while Image Studio's last batch was queueing starts the new batch once that one has queued", async () => {
    // App keeps the launch the studio opened the builder with; the return must reach the studio as
    // it is when Generate is pressed, not as it was when the builder opened (PR #3658 review).
    let release;
    const hold = new Promise((resolve) => { release = resolve; });
    const fallback = globalThis.fetch.getMockImplementation();
    globalThis.fetch.mockImplementation(async (url, options = {}) => {
      if (new URL(url).pathname.endsWith("/image/jobs") && options.method === "POST") await hold;
      return fallback(url, options);
    });
    await act(async () => root.render(<App />));
    await settle();
    await navigate("Image");
    await click(batchToggle());
    await openBuilder(container.querySelector('button[data-tool="promptBuilder"]'));
    const first = await rollFour();
    await click(generateButton());
    await settle({ lazy: true });
    expect(builder()).toBeNull();

    // The job API has not answered: the studio shows the first batch queueing when the builder opens.
    await vi.waitFor(() => expect(container.querySelector(".batch-run-progress").textContent).toContain("Processed 0/4"));
    await openBuilder(container.querySelector('button[data-tool="promptBuilder"]'));
    await click(buttonByText(builder(), "Batch Roulette"));
    await click(buttonByText(builder(), "Roll batch"));
    const second = listed();
    expect(second).toHaveLength(4);
    expect(generateButton().disabled).toBe(true);

    release();
    await vi.waitFor(() => expect(imageJobs).toHaveLength(4));
    await vi.waitFor(() => expect(generateButton().disabled).toBe(false));
    await click(generateButton());
    await settle({ lazy: true });

    expect(builder()).toBeNull();
    await vi.waitFor(() => expect(imageJobs).toHaveLength(8));
    expect(imageJobs.map((job) => job.prompt)).toEqual([...first, ...second]);
    expect(container.querySelector('textarea[aria-label="Batch prompts"]').value).toBe(second.join("\n"));
    expect(container.textContent).not.toContain("Batch Roulette did not start");
  });
  // SW-7479 gave Video and Character Studio a batch mode: App.promptBuilderBatch.studios.test.jsx.
});

// PR #3658 review: Generate saves the list before it hands it over, and the user can leave the
// builder while that save is pending. Work they discarded must never run or move them anywhere.
describe("a Batch Roulette discarded while its save is pending", () => {
  let releaseSave;
  let deleted;

  beforeEach(() => {
    deleted = [];
    const hold = new Promise((resolve) => { releaseSave = resolve; });
    const fallback = globalThis.fetch.getMockImplementation();
    globalThis.fetch.mockImplementation(async (url, options = {}) => {
      const path = new URL(url).pathname;
      if (path.endsWith("/prompt-batches") && options.method === "POST") await hold;
      if (path.includes("/prompt-batches/") && options.method === "DELETE") {
        deleted.push(path);
        return response({});
      }
      return fallback(url, options);
    });
  });

  const navItem = (label) => [...container.querySelectorAll(".nav-item")].find((button) => button.textContent === label);
  const studioList = () => container.querySelector('textarea[aria-label="Batch prompts"]');

  async function openImageStudioBuilder() {
    await act(async () => root.render(<App />));
    await settle();
    await navigate("Image");
    await click(batchToggle());
    await openBuilder(container.querySelector('button[data-tool="promptBuilder"]'));
  }

  // Generate, then leave through `leave` and answer Discard while the save is still pending; then
  // let the save succeed.
  async function generateThenDiscard(leave) {
    await rollFour();
    await click(generateButton());
    await settle();
    expect(builder()).not.toBeNull();
    expect(imageJobs).toEqual([]);
    await leave();
    await settle();
    await click(buttonByText(document.querySelector(".app-confirm-modal"), "Discard"));
    await settle({ lazy: true });
    await act(async () => releaseSave());
    await settle({ lazy: true });
    // Give a stray delivery every chance to queue jobs.
    await act(async () => new Promise((resolve) => setTimeout(resolve, 50)));
  }

  it("from Image Studio, Exit and Discard: no batch runs, the studio's list is untouched and the saved batch is deleted", async () => {
    await openImageStudioBuilder();
    const before = studioList().value;
    await generateThenDiscard(() => click(buttonByText(builder(), "Exit")));

    expect(builder()).toBeNull();
    expect(imageJobs).toEqual([]);
    expect(studioList().value).toBe(before);
    expect(container.querySelector(".batch-run-progress")).toBeNull();
    await vi.waitFor(() => expect(deleted).toEqual(["/api/v1/prompt-batches/batch-1"]));
  });

  it("from Image Studio, leaving through the app's navigation: Image Studio does not come back and no batch runs", async () => {
    await openImageStudioBuilder();
    // The builder covers the shell; dispatching on the hidden nav button stands in for any
    // navigation that reaches App's page-exit path while it is open.
    await generateThenDiscard(() => click(navItem("Assets")));

    expect(builder()).toBeNull();
    expect(container.querySelector(".image-studio")).toBeNull();
    expect(imageJobs).toEqual([]);
    await vi.waitFor(() => expect(deleted).toEqual(["/api/v1/prompt-batches/batch-1"]));
  });

  it("from the main navigation, discarded on the way to another page: Image Studio does not open and no batch runs", async () => {
    await act(async () => root.render(<App />));
    await settle();
    await click(navItem("Prompt Builder"));
    await settle({ lazy: true });
    const picker = document.querySelector(".prompt-builder-target[role='dialog']");
    await click(buttonByText(picker, "Open Prompt Builder"));
    await settle({ lazy: true });
    await generateThenDiscard(() => click(navItem("Video")));

    // The user went where they asked, and the builder closed; the saved batch did not move them to
    // Image Studio.
    expect(builder()).toBeNull();
    expect(container.querySelector(".image-studio")).toBeNull();
    expect(container.querySelector(".video-studio")).not.toBeNull();
    expect(imageJobs).toEqual([]);
    await vi.waitFor(() => expect(deleted).toEqual(["/api/v1/prompt-batches/batch-1"]));
  });
});
