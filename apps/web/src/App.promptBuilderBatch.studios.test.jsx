import React, { act } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { App } from "./App.jsx";
import { resetAccessTokenForTests } from "./accessToken.js";
import { changeField, FakeEventSource, response, settle } from "./main.testSupport.jsx";
import { click, mountRoot, unmountRoot } from "./testUtils/dom.js";
import { writeWorkflowEmbedNoticeSeen } from "./workflowEmbed.js";

// SW-7479: Batch Roulette from Video Studio (both shells) and Character Studio (Test and Angles),
// end to end through the real App, the real builder and the real studios, with the HTTP API stubbed.
// Generate queues one job per prompt with the studio's current settings through the shared batch
// fan-out (batchFanOut.js), shows progress in the studio and cancels the rest. No model runs.
// The render-cap confirmation tests lower the shared cap (constants.js, 100 renders) to 3 so a batch
// of four rolls meets it; every other test runs with the real cap.
const renderCap = vi.hoisted(() => ({ override: null }));
vi.mock("./constants.js", async (original) => {
  const actual = await original();
  return {
    ...actual,
    get BATCH_RENDER_CAP() {
      return renderCap.override ?? actual.BATCH_RENDER_CAP;
    },
  };
});

let root;
let container;
let posts;
// Every job the stubbed API created, in order.
let created;

const WAN = {
  id: "wan_t2v", name: "Wan T2V", type: "video", capabilities: ["text_to_video", "image_to_video"], recommended: true,
  limits: { durations: [4, 6, 8], fps: [24, 25, 30], resolutions: ["768x512", "1280x720"] },
  defaults: { duration: 6, resolution: "1280x720", fps: 24 },
};
// A second video model whose sizes and durations the first does not share, so a batch built with
// the first model's settings is visible in its jobs.
const LTX = {
  id: "ltx_2_3", name: "LTX", type: "video", capabilities: ["text_to_video", "image_to_video"],
  limits: { durations: [5, 10], fps: [24, 25, 30], resolutions: ["960x544"] },
  defaults: { duration: 10, resolution: "960x544", fps: 25 },
};
const ANGLE_MODEL = {
  id: "instantid", name: "InstantID", type: "image", family: "sdxl", ui: { viewAngles: ["front", "left", "right"], poseLibrary: true },
};
// An image model with one wide size Z-Image does not offer, and the native controls (minDimension)
// that give Simple Image Studio its negative prompt box.
const WIDE = { id: "wide_image", name: "Wide", type: "image", family: "sdxl", limits: { resolutions: ["1344x768"], minDimension: 256 } };
const MODELS = [
  { id: "z_image_turbo", name: "Z-Image", type: "image", family: "z-image" },
  ANGLE_MODEL,
  WIDE,
  WAN,
  LTX,
];
const keypoints = Array.from({ length: 18 }, (_, index) => [0.5, index / 18]);
const POSE_LIBRARY = {
  version: 1,
  categories: ["standing"],
  poses: ["standing_01", "standing_02"].map((id, index) => ({
    id, category: "standing", label: `Standing 0${index + 1}`, preview: `poses/${id}.png`, keypoints,
  })),
};
const CHARACTER = {
  id: "character-1", name: "Mira", type: "person", description: "", looks: [], loras: [],
  references: [{ assetId: "ref-1", approved: true }], approvedReferences: [{ assetId: "ref-1" }],
};

function createJob(kind, payload) {
  const number = created.length + 1;
  const job = {
    id: `${kind}-job-${number}`, type: `${kind}_generate`, projectId: "project-1", status: "queued", revision: 0,
    createdAt: new Date(Date.UTC(2026, 11, 9, 10, 0, number)).toISOString(),
    updatedAt: new Date(Date.UTC(2026, 11, 9, 10, 0, number)).toISOString(), payload, result: {},
  };
  created.push(job);
  return job;
}

beforeEach(() => {
  globalThis.IS_REACT_ACT_ENVIRONMENT = true;
  ({ root, container } = mountRoot());
  localStorage.clear();
  resetAccessTokenForTests();
  window.innerWidth = 1440;
  writeWorkflowEmbedNoticeSeen(true);
  FakeEventSource.instances = [];
  window.EventSource = FakeEventSource;
  posts = [];
  created = [];
  renderCap.override = null;
  vi.stubGlobal("fetch", vi.fn(async (url, options = {}) => {
    const path = new URL(url, "http://localhost").pathname;
    if (path.endsWith("/poses/index.json")) return response(POSE_LIBRARY);
    if (path.endsWith("/health")) return response({ status: "ok" });
    if (path.endsWith("/access")) return response({ authRequired: false });
    if (path.endsWith("/projects")) return response([{ id: "project-1", name: "Noir" }]);
    if (path.endsWith("/ui-preferences")) return response({ simpleUi: false });
    if (path.endsWith("/jobs/events/ticket")) return response({ ticket: "ticket" });
    if (path.endsWith("/models")) return response(MODELS);
    if (path.endsWith("/characters") && options.method !== "POST") return response([CHARACTER]);
    if (options.method === "POST") {
      const body = JSON.parse(options.body ?? "{}");
      if (path.endsWith("/jobs/cancel")) {
        posts.push({ path, body });
        return response({ jobs: created.filter((job) => body.jobIds.includes(job.id)).map((job) => ({ ...job, status: "canceled", revision: 5 })) });
      }
      const kind = path.endsWith("/video/jobs") ? "video" : path.endsWith("/image/jobs") ? "image" : path.endsWith("/test-jobs") ? "test" : null;
      if (kind) {
        posts.push({ path, body });
        return response(createJob(kind, body));
      }
    }
    return response([]);
  }));
});

afterEach(async () => {
  resetAccessTokenForTests();
  await unmountRoot(root, container);
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

const builder = () => document.querySelector('.prompt-builder[role="dialog"]');
const picker = () => document.querySelector(".prompt-builder-target[role='dialog']");
const buttonByText = (scope, text) => [...scope.querySelectorAll("button")].find((button) => button.textContent.trim() === text);
const listed = () => [...builder().querySelectorAll(".prompt-builder-batch-list .prompt-builder-batch-prompt")].map((item) => item.textContent);
const generateButton = () => [...builder().querySelectorAll(".prompt-builder-batch button")].find((button) => button.textContent.startsWith("Generate"));
const posted = (suffix) => posts.filter((entry) => entry.path.endsWith(suffix)).map((entry) => entry.body);
const savedBatchPosts = () => globalThis.fetch.mock.calls.filter(([url, options]) => String(url).endsWith("/prompt-batches") && options?.method === "POST");

async function renderApp() {
  await act(async () => root.render(<App />));
  await settle();
}

async function navigate(label) {
  await click([...container.querySelectorAll(".nav-item, .su-nav-item")].find((button) => button.textContent.trim() === label));
  await settle();
}

async function switchToSimple() {
  await click(buttonByText(container.querySelector(".sidebar-footer"), "Simple"));
  await settle();
  expect(container.querySelector(".su-root")).not.toBeNull();
}

async function openBuilder(button) {
  expect(button).toBeTruthy();
  await click(button);
  await settle();
  expect(builder()).not.toBeNull();
}

async function openFromNavigation(studio, modelName) {
  await navigate("Prompt Builder");
  const radio = [...picker().querySelectorAll('input[type="radio"]')].find((input) => input.parentElement.textContent.trim() === studio);
  await click(radio);
  if (modelName) {
    const select = picker().querySelector("select");
    await changeField(select, [...select.options].find((option) => option.textContent === modelName).value);
  }
  await click(buttonByText(picker(), "Open Prompt Builder"));
  await settle();
  expect(builder()).not.toBeNull();
}

// Roulette once, pin the Subject step and roll a batch of four (the Style step pinned empty, as in
// App.promptBuilderBatch.test.jsx, keeps every prompt under the model's length limit).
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

async function generate() {
  expect(generateButton().disabled).toBe(false);
  // A studio with no prompt-batch list: no "replaces the batch list" note.
  expect(builder().querySelector("#prompt-builder-batch-replaces-note")).toBeNull();
  await click(generateButton());
  await settle();
  expect(builder()).toBeNull();
}

async function completeJob(job, revision = 1) {
  await act(async () => FakeEventSource.instances[0].listeners["job.updated"]({
    data: JSON.stringify({ ...job, status: "completed", revision, updatedAt: new Date(Date.UTC(2026, 11, 9, 11, 0, revision)).toISOString() }),
  }));
}

// Progress shows, one job completes, and Cancel remaining cancels the other three in one request.
// The run then has nothing active, so Clear replaces Cancel remaining: the cancel has landed.
async function expectProgressAndCancel(scope, jobs) {
  const status = () => scope().querySelector(".prompt-batch-status");
  await vi.waitFor(() => expect(status().textContent).toContain("Batch Roulette: 0/4 done"));
  await completeJob(jobs[0]);
  await vi.waitFor(() => expect(status().textContent).toContain("Batch Roulette: 1/4 done"));
  await click(buttonByText(status(), "Cancel remaining"));
  await settle();
  expect(posted("/jobs/cancel")).toEqual([{ jobIds: jobs.slice(1).map((job) => job.id) }]);
  await vi.waitFor(() => expect(buttonByText(status(), "Clear")).toBeTruthy());
}

const createdJobs = (kind) => created.filter((job) => job.id.startsWith(`${kind}-job-`));

describe("Batch Roulette from Video Studio (SW-7479 AC1)", () => {
  it("Advanced: N = 4 queues 4 video jobs with the studio's settings, each its own prompt, shows progress and cancels the rest", async () => {
    await renderApp();
    await navigate("Video");
    const studio = () => container.querySelector(".video-studio");
    const promptBox = () => studio().querySelector('textarea[aria-label="Prompt"]');
    const typed = promptBox().value;
    await openBuilder(studio().querySelector('button[data-tool="promptBuilder"]'));
    const prompts = await rollFour();
    await generate();

    await vi.waitFor(() => expect(posted("/video/jobs")).toHaveLength(4));
    const jobs = posted("/video/jobs");
    expect(jobs.map((job) => job.prompt)).toEqual(prompts);
    for (const job of jobs) {
      expect(job).toMatchObject({ model: "wan_t2v", mode: "text_to_video", width: 1280, height: 720, duration: 6, fps: 24 });
    }
    // Generate saves no prompt batch for Video Studio, and the prompt box keeps what it had.
    expect(savedBatchPosts()).toEqual([]);
    expect(promptBox().value).toBe(typed);
    expect(studio()).not.toBeNull();
    await expectProgressAndCancel(studio, createdJobs("video"));
  });

  it("from the main navigation with another model: the batch runs with that model's defaults, not the old model's", async () => {
    // Video Studio was left on Wan at 1280x720 for 8 s; LTX offers neither, so its defaults apply.
    localStorage.setItem("sceneworks-studio-video-project-1", JSON.stringify({ model: "wan_t2v", resolution: "1280x720", duration: 8 }));
    await renderApp();
    await openFromNavigation("Video Studio", "LTX");
    const prompts = await rollFour();
    await generate();

    expect(container.querySelector(".video-studio")).not.toBeNull();
    await vi.waitFor(() => expect(posted("/video/jobs")).toHaveLength(4));
    const jobs = posted("/video/jobs");
    expect(jobs.map((job) => job.prompt)).toEqual(prompts);
    for (const job of jobs) {
      expect(job).toMatchObject({ model: "ltx_2_3", width: 960, height: 544, duration: 10 });
    }
  });

  it("Simple: N = 4 queues 4 video jobs with the studio's model, each its own prompt, with progress and cancel", async () => {
    await renderApp();
    await click(buttonByText(container.querySelector(".sidebar-footer"), "Simple"));
    await settle();
    await click([...container.querySelectorAll(".su-nav-item")].find((button) => button.textContent.trim() === "Video"));
    await settle();
    await openBuilder(container.querySelector('button[data-tool="promptBuilder"]'));
    const prompts = await rollFour();
    await generate();

    await vi.waitFor(() => expect(posted("/video/jobs")).toHaveLength(4));
    const jobs = posted("/video/jobs");
    expect(jobs.map((job) => job.prompt)).toEqual(prompts);
    for (const job of jobs) expect(job).toMatchObject({ model: "wan_t2v", width: 1280, height: 720, duration: 6 });
    expect(container.querySelector("#su-video-prompt").value).toBe("");
    await expectProgressAndCancel(() => container.querySelector(".su-root"), createdJobs("video"));
  });

  it("a running Video batch turns Generate off with its reason; Image Studio's batch does not", async () => {
    let release;
    const hold = new Promise((resolve) => { release = resolve; });
    const fallback = globalThis.fetch.getMockImplementation();
    globalThis.fetch.mockImplementation(async (url, options = {}) => {
      if (new URL(url).pathname.endsWith("/video/jobs") && options.method === "POST") await hold;
      return fallback(url, options);
    });
    await renderApp();
    await navigate("Video");
    await openBuilder(container.querySelector('.video-studio button[data-tool="promptBuilder"]'));
    await rollFour();
    await generate();
    // The job API has not answered, so the batch is still queueing.
    await openBuilder(container.querySelector('.video-studio button[data-tool="promptBuilder"]'));
    await click(buttonByText(builder(), "Batch Roulette"));
    await click(buttonByText(builder(), "Roll batch"));
    expect(generateButton().disabled).toBe(true);
    expect(builder().querySelector("#prompt-builder-batch-generate-note").textContent).toMatch(/^Video Studio is still running a batch/);
    release();
  });
});

describe("Batch Roulette from Character Studio (SW-7479 AC2)", () => {
  it("Test tab: N = 4 queues 4 test jobs with the tab's settings, each its own prompt, shows progress and cancels the rest", async () => {
    await renderApp();
    await navigate("Characters");
    await click(container.querySelector("#character-tab-test"));
    const panel = () => container.querySelector("#character-panel-test");
    await openBuilder(panel().querySelector('button[data-tool="promptBuilder"]'));
    const prompts = await rollFour();
    await generate();

    await vi.waitFor(() => expect(posted("/test-jobs")).toHaveLength(4));
    const jobs = posted("/test-jobs");
    expect(posts.every((entry) => !entry.path.endsWith("/test-jobs") || entry.path.includes("/characters/character-1/"))).toBe(true);
    expect(jobs.map((job) => job.prompt)).toEqual(prompts);
    for (const job of jobs) expect(job).toMatchObject({ model: "z_image_turbo", count: 4, width: 1024, height: 1024, lookId: null });
    // The studio stays on Character Studio (a single test opens the Queue), and no batch is saved.
    expect(container.querySelector("#character-panel-test")).not.toBeNull();
    expect(savedBatchPosts()).toEqual([]);
    await expectProgressAndCancel(panel, createdJobs("test"));
  });

  it("Angles tab: N = 4 queues 4 angle-set jobs with the panel's backbone, reference and negative prompt, each its own prompt", async () => {
    await renderApp();
    await navigate("Characters");
    await click(container.querySelector("#character-tab-angles"));
    const panel = () => container.querySelector("#character-panel-angles");
    await openBuilder(panel().querySelector('button[data-tool="promptBuilder"]'));
    const prompts = await rollFour();
    await generate();

    await vi.waitFor(() => expect(posted("/image/jobs")).toHaveLength(4));
    const jobs = posted("/image/jobs");
    expect(jobs.map((job) => job.prompt)).toEqual(prompts);
    for (const job of jobs) {
      expect(job).toMatchObject({ mode: "character_image", model: "instantid", characterId: "character-1", referenceAssetId: "ref-1", count: 1 });
      expect(job.advanced.angleSet).toBe(true);
      // The panel's seeded angle-set negative prompt rides on every job.
      expect(job.negativePrompt).toMatch(/^hat, hood, hoodie/);
    }
    await expectProgressAndCancel(panel, createdJobs("image"));
  });

  it("from the main navigation: Character Studio opens on the Test tab with the batch running on the picked model", async () => {
    await renderApp();
    await openFromNavigation("Character Studio", "InstantID");
    const prompts = await rollFour();
    await generate();

    expect(container.querySelector("#character-tab-test").getAttribute("aria-selected")).toBe("true");
    await vi.waitFor(() => expect(posted("/test-jobs")).toHaveLength(4));
    const jobs = posted("/test-jobs");
    expect(jobs.map((job) => job.prompt)).toEqual(prompts);
    for (const job of jobs) expect(job.model).toBe("instantid");
  });

  it("Poses tab: with no pose picked, the batch does not start and says to pick a pose", async () => {
    await renderApp();
    await navigate("Characters");
    await click(container.querySelector("#character-tab-poses"));
    const panel = () => container.querySelector("#character-panel-poses");
    await openBuilder(panel().querySelector('button[data-tool="promptBuilder"]'));
    await rollFour();
    await generate();
    await vi.waitFor(() => expect(panel().querySelector('.prompt-batch-status [role="alert"]').textContent)
      .toBe("Batch Roulette did not start: pick at least one pose first."));
    expect(posted("/image/jobs")).toEqual([]);
  });

  it("Poses tab: N = 4 prompts × 2 picked poses count 8 renders against the cap; each job is its own prompt with both poses", async () => {
    renderCap.override = 7;
    await renderApp();
    await navigate("Characters");
    await click(container.querySelector("#character-tab-poses"));
    const panel = () => container.querySelector("#character-panel-poses");
    for (const label of ["Standing 01", "Standing 02"]) {
      await vi.waitFor(() => expect(panel().querySelector(`button[aria-label*="pose ${label}"]`)).not.toBeNull());
      await click(panel().querySelector(`button[aria-label*="pose ${label}"]`));
    }
    await openBuilder(panel().querySelector('button[data-tool="promptBuilder"]'));
    const prompts = await rollFour();
    await generate();
    const confirmation = () => panel().querySelector('.prompt-batch-status [role="alertdialog"]');
    await vi.waitFor(() => expect(confirmation()).not.toBeNull());
    expect(confirmation().textContent).toContain("Queue 8 images? That’s a large batch.");
    expect(posted("/image/jobs")).toEqual([]);
    await click(buttonByText(confirmation(), "Queue 8"));

    await vi.waitFor(() => expect(posted("/image/jobs")).toHaveLength(4));
    const jobs = posted("/image/jobs");
    expect(jobs.map((job) => job.prompt)).toEqual(prompts);
    for (const job of jobs) {
      expect(job).toMatchObject({ mode: "character_image", model: "instantid", characterId: "character-1", referenceAssetId: "ref-1", count: 1 });
      expect(job.advanced.poses.map((pose) => pose.id)).toEqual(["standing_01", "standing_02"]);
    }
  });
});

describe("Batch Roulette from Simple Image Studio (SW-7479, E18)", () => {
  const studio = () => container.querySelector(".su-root");

  it("N = 4 queues 4 image jobs with the studio's settings, each its own prompt, shows progress and cancels the rest", async () => {
    await renderApp();
    await switchToSimple();
    const promptBox = () => container.querySelector("#su-image-prompt");
    const typed = promptBox().value;
    await openBuilder(container.querySelector('button[data-tool="promptBuilder"]'));
    const prompts = await rollFour();
    await generate();

    await vi.waitFor(() => expect(posted("/image/jobs")).toHaveLength(4));
    const jobs = posted("/image/jobs");
    expect(jobs.map((job) => job.prompt)).toEqual(prompts);
    // Every job carries the same studio settings; only the prompt differs.
    const settings = jobs.map(({ prompt: _prompt, ...rest }) => rest);
    expect(settings[0]).toMatchObject({ model: "z_image_turbo", count: 1 });
    for (const entry of settings) expect(entry).toEqual(settings[0]);
    expect(savedBatchPosts()).toEqual([]);
    expect(promptBox().value).toBe(typed);
    await expectProgressAndCancel(studio, createdJobs("image"));
  });

  it("from the main navigation with another model: the batch uses that model's size, and the negative box rides on every job", async () => {
    await renderApp();
    await switchToSimple();
    await navigate("Prompt Builder");
    await click([...picker().querySelectorAll('input[type="radio"]')].find((input) => input.parentElement.textContent.trim() === "Image Studio"));
    const select = picker().querySelector("select");
    await changeField(select, "wide_image");
    await click(buttonByText(picker(), "Open Prompt Builder"));
    await settle();
    const prompts = await rollFour();
    await generate();

    // Z-Image's square size is not one Wide offers, so Wide's own size applies.
    await vi.waitFor(() => expect(posted("/image/jobs")).toHaveLength(4));
    expect(posted("/image/jobs").map((job) => job.prompt)).toEqual(prompts);
    for (const job of posted("/image/jobs")) expect(job).toMatchObject({ model: "wide_image", width: 1344, height: 768 });

    // Wide shows the negative prompt box: a second batch sends it with every prompt.
    const negative = container.querySelector("#su-image-negative");
    await changeField(negative, "blurry, watermark");
    await vi.waitFor(() => expect(studio().querySelector(".prompt-batch-status").textContent).toContain("0/4 done"));
    await openBuilder(container.querySelector('button[data-tool="promptBuilder"]'));
    await click(buttonByText(builder(), "Batch Roulette"));
    await click(buttonByText(builder(), "Roll batch"));
    await generate();
    await vi.waitFor(() => expect(posted("/image/jobs")).toHaveLength(8));
    // Each job's negative is the box merged with that prompt's own negative phrases (the subject
    // picks add some), box phrases first.
    for (const job of posted("/image/jobs").slice(4)) {
      expect(job.model).toBe("wide_image");
      expect(job.negativePrompt).toMatch(/^blurry, watermark(, |$)/);
    }
  });
});

describe("Batch Roulette render-cap confirmation (SW-7479)", () => {
  const confirmation = (scope) => scope.querySelector('.prompt-batch-status [role="alertdialog"]');

  it("Simple Image Studio: a batch over the render cap waits for Queue N", async () => {
    renderCap.override = 3;
    await renderApp();
    await switchToSimple();
    const studio = () => container.querySelector(".su-root");
    await openBuilder(container.querySelector('button[data-tool="promptBuilder"]'));
    await rollFour();
    await generate();
    await vi.waitFor(() => expect(confirmation(studio())).not.toBeNull());
    expect(confirmation(studio()).textContent).toContain("Queue 4 images? That’s a large batch.");
    expect(posted("/image/jobs")).toEqual([]);
    await click(buttonByText(confirmation(studio()), "Queue 4"));
    await vi.waitFor(() => expect(posted("/image/jobs")).toHaveLength(4));
  });

  it("Video Studio: a batch over the render cap waits for Queue N; Cancel queues nothing", async () => {
    renderCap.override = 3;
    await renderApp();
    await navigate("Video");
    const studio = () => container.querySelector(".video-studio");
    await openBuilder(studio().querySelector('button[data-tool="promptBuilder"]'));
    await rollFour();
    await generate();
    await vi.waitFor(() => expect(confirmation(studio())).not.toBeNull());
    expect(confirmation(studio()).textContent).toContain("Queue 4 videos? That’s a large batch.");
    // Focus moves to the confirmation when it opens (the shared BatchConfirm).
    expect(confirmation(studio()).getAttribute("aria-label")).toBe("Confirm a large batch");
    expect(document.activeElement).toBe(confirmation(studio()));
    expect(posted("/video/jobs")).toEqual([]);
    await click(buttonByText(confirmation(studio()), "Cancel"));
    expect(confirmation(studio())).toBeNull();
    expect(posted("/video/jobs")).toEqual([]);

    await openBuilder(studio().querySelector('button[data-tool="promptBuilder"]'));
    await click(buttonByText(builder(), "Batch Roulette"));
    await click(buttonByText(builder(), "Roll batch"));
    await generate();
    await vi.waitFor(() => expect(confirmation(studio())).not.toBeNull());
    await click(buttonByText(confirmation(studio()), "Queue 4"));
    await vi.waitFor(() => expect(posted("/video/jobs")).toHaveLength(4));
  });

  it("Character Studio Angles: the cap counts every view the jobs make (4 prompts × 3 angles)", async () => {
    renderCap.override = 3;
    await renderApp();
    await navigate("Characters");
    await click(container.querySelector("#character-tab-angles"));
    const panel = () => container.querySelector("#character-panel-angles");
    await openBuilder(panel().querySelector('button[data-tool="promptBuilder"]'));
    await rollFour();
    await generate();
    await vi.waitFor(() => expect(confirmation(panel())).not.toBeNull());
    expect(confirmation(panel()).textContent).toContain("Queue 12 images? That’s a large batch.");
    expect(posted("/image/jobs")).toEqual([]);
    await click(buttonByText(confirmation(panel()), "Queue 12"));
    await vi.waitFor(() => expect(posted("/image/jobs")).toHaveLength(4));
  });
});

// SW-7479 review: the option check Generate obeys, Character Studio's shared run, two studios'
// runs at once, and Simple Video's main-navigation model switch.
describe("Batch Roulette alongside the studios' other rules (SW-7479)", () => {
  const optionsServer = globalThis.__sceneworksOptionsTestServer;
  afterEach(() => { globalThis.__sceneworksOptionsTestServer = optionsServer; });
  // The option check refuses one kind of request with `detail`; every other request passes.
  const refuse = (refusedKind, detail) => {
    globalThis.__sceneworksOptionsTestServer = async ({ kind, requests }) => (kind === refusedKind
      ? requests.map(() => ({ state: "invalid", refusal: { code: "invalid_generation_option", field: "model", detail, context: {} } }))
      : optionsServer({ kind, requests }));
  };
  const status = (scope) => scope.querySelector(".prompt-batch-status");

  it("Video Studio: settings the option check refuses turn the builder's Generate off with the reason", async () => {
    refuse("video", "Wan cannot render this clip here.");
    await renderApp();
    await navigate("Video");
    const studio = () => container.querySelector(".video-studio");
    await vi.waitFor(() => expect(studio().textContent).toContain("Wan cannot render this clip here."));
    await openBuilder(studio().querySelector('button[data-tool="promptBuilder"]'));
    await click(buttonByText(builder(), "Batch Roulette"));
    await click(buttonByText(builder(), "Roll batch"));
    expect(generateButton().disabled).toBe(true);
    expect(builder().querySelector("#prompt-builder-batch-generate-note").textContent)
      .toBe("Video Studio cannot run a prompt batch now: Wan cannot render this clip here.");
  });

  it("from the main navigation, settings the option check refuses stop the batch with the reason (Video, Character Test)", async () => {
    refuse("video", "Wan cannot render this clip here.");
    await renderApp();
    await openFromNavigation("Video Studio", "Wan T2V");
    await rollFour();
    await generate();
    await vi.waitFor(() => expect(status(container.querySelector(".video-studio")).textContent)
      .toBe("Batch Roulette did not start: Wan cannot render this clip here."));

    refuse("characterTest", "This look cannot be tested here.");
    await openFromNavigation("Character Studio", "Z-Image");
    await rollFour();
    await generate();
    await vi.waitFor(() => expect(status(container.querySelector("#character-panel-test")).textContent)
      .toBe("Batch Roulette did not start: This look cannot be tested here."));
    expect(posted("/video/jobs")).toEqual([]);
    expect(posted("/test-jobs")).toEqual([]);
  });

  it("Character Studio: the panel that started the run shows its controls; the others show a labelled notice", async () => {
    await renderApp();
    await navigate("Characters");
    await click(container.querySelector("#character-tab-angles"));
    const angles = () => container.querySelector("#character-panel-angles");
    await openBuilder(angles().querySelector('button[data-tool="promptBuilder"]'));
    await rollFour();
    await generate();
    await vi.waitFor(() => expect(status(angles()).textContent).toContain("Batch Roulette: 0/4 done"));
    expect(buttonByText(status(angles()), "Cancel remaining")).toBeTruthy();

    for (const tab of ["test", "poses"]) {
      await click(container.querySelector(`#character-tab-${tab}`));
      const panel = container.querySelector(`#character-panel-${tab}`);
      expect(status(panel).textContent).toBe("Angles batch running: 0 of 4");
      expect(status(panel).querySelector("button")).toBeNull();
    }
    await click(container.querySelector("#character-tab-angles"));
    await click(buttonByText(status(angles()), "Cancel remaining"));
    await settle();
    await vi.waitFor(() => expect(buttonByText(status(angles()), "Clear")).toBeTruthy());
    await click(container.querySelector("#character-tab-test"));
    expect(status(container.querySelector("#character-panel-test"))).toBeNull();
  });

  it("Video and Character Studio batches run at once with separate progress and cancel", async () => {
    await renderApp();
    await navigate("Video");
    await openBuilder(container.querySelector('.video-studio button[data-tool="promptBuilder"]'));
    await rollFour();
    await generate();
    await vi.waitFor(() => expect(posted("/video/jobs")).toHaveLength(4));

    await navigate("Characters");
    await click(container.querySelector("#character-tab-test"));
    const test = () => container.querySelector("#character-panel-test");
    await openBuilder(test().querySelector('button[data-tool="promptBuilder"]'));
    await rollFour();
    await generate();
    await vi.waitFor(() => expect(posted("/test-jobs")).toHaveLength(4));
    await vi.waitFor(() => expect(status(test()).textContent).toContain("Batch Roulette: 0/4 done"));

    // A video job completing moves only Video Studio's count; cancelling Character Studio's run
    // cancels only its own jobs.
    await completeJob(createdJobs("video")[0]);
    await vi.waitFor(() => expect(status(test()).textContent).toContain("Batch Roulette: 0/4 done"));
    await click(buttonByText(status(test()), "Cancel remaining"));
    await settle();
    expect(posted("/jobs/cancel")).toEqual([{ jobIds: createdJobs("test").map((job) => job.id) }]);
    await vi.waitFor(() => expect(buttonByText(status(test()), "Clear")).toBeTruthy());

    await navigate("Video");
    const video = () => container.querySelector(".video-studio");
    await vi.waitFor(() => expect(status(video()).textContent).toContain("Batch Roulette: 1/4 done"));
    await click(buttonByText(status(video()), "Cancel remaining"));
    await settle();
    expect(posted("/jobs/cancel").at(-1)).toEqual({ jobIds: createdJobs("video").slice(1).map((job) => job.id) });
    await vi.waitFor(() => expect(buttonByText(status(video()), "Clear")).toBeTruthy());
  });

  it("Simple Video from the main navigation with another model: the batch runs with that model's defaults", async () => {
    await renderApp();
    await switchToSimple();
    await navigate("Video");
    await navigate("Prompt Builder");
    await click([...picker().querySelectorAll('input[type="radio"]')].find((input) => input.parentElement.textContent.trim() === "Video Studio"));
    await changeField(picker().querySelector("select"), "ltx_2_3");
    await click(buttonByText(picker(), "Open Prompt Builder"));
    await settle();
    const prompts = await rollFour();
    await generate();

    await vi.waitFor(() => expect(posted("/video/jobs")).toHaveLength(4));
    const jobs = posted("/video/jobs");
    expect(jobs.map((job) => job.prompt)).toEqual(prompts);
    // Wan's 1280x720 for 6 s is not on offer for LTX, so LTX's own size and length apply.
    for (const job of jobs) expect(job).toMatchObject({ model: "ltx_2_3", width: 960, height: 544, duration: 10 });
  });
});

// SW-7479: the option check judges a studio's draft with its prompt box, and the API refuses an
// empty prompt for a video or image job (crates/sceneworks-options request_validation.rs and
// request_validation/shape.rs). A batch sends its own prompts, so an empty box must not stop it;
// each request is checked as sent instead, and a prompt problem fails only its own entry.
describe("Batch Roulette with an empty prompt box (SW-7479)", () => {
  const optionsServer = globalThis.__sceneworksOptionsTestServer;
  afterEach(() => { globalThis.__sceneworksOptionsTestServer = optionsServer; });
  const promptRefusal = (detail) => ({ state: "invalid", refusal: { code: "invalid_generation_option", field: "prompt", detail, context: {} } });
  // The API's prompt rule for video and image jobs, plus any prompt `refusedPrompt` names.
  const promptRule = (refusedPrompt = null) => {
    globalThis.__sceneworksOptionsTestServer = async ({ kind, requests }) => {
      const results = await optionsServer({ kind, requests });
      return requests.map((payload, index) => {
        if ((kind === "video" || kind === "image") && !String(payload.prompt ?? "").trim()) return promptRefusal("prompt must be between 1 and 4000 characters");
        if (refusedPrompt && payload.prompt === refusedPrompt) return promptRefusal("This prompt is too long for the model.");
        return results[index];
      });
    };
  };
  async function rollTwo() {
    await click(builder().querySelector('button[aria-label="Pin Style step"]'));
    await click(buttonByText(builder(), "Roulette"));
    await click(builder().querySelector('button[aria-label="Pin Subject step"]'));
    await click(buttonByText(builder(), "Batch Roulette"));
    await changeField(builder().querySelector("#prompt-builder-batch-count"), "2");
    await click(buttonByText(builder(), "Roll batch"));
    const prompts = listed();
    expect(prompts).toHaveLength(2);
    return prompts;
  }

  it("a fresh Video Studio with its prompt box emptied: Batch Roulette N = 2, Generate starts 2 jobs", async () => {
    promptRule();
    await renderApp();
    await navigate("Video");
    const studio = () => container.querySelector(".video-studio");
    // A fresh Video Studio seeds a starter prompt; the user empties it.
    await changeField(studio().querySelector('textarea[aria-label="Prompt"]'), "");
    // The studio's own check refuses the empty box, as the API does.
    await vi.waitFor(() => expect(studio().textContent).toContain("prompt must be between 1 and 4000 characters"));
    await openBuilder(studio().querySelector('button[data-tool="promptBuilder"]'));
    const prompts = await rollTwo();
    await generate();
    await vi.waitFor(() => expect(posted("/video/jobs")).toHaveLength(2));
    expect(posted("/video/jobs").map((job) => job.prompt)).toEqual(prompts);
  });

  it("Character Studio Angles with its prompt box cleared: Batch Roulette N = 2, Generate starts 2 jobs", async () => {
    promptRule();
    await renderApp();
    await navigate("Characters");
    await click(container.querySelector("#character-tab-angles"));
    const panel = () => container.querySelector("#character-panel-angles");
    await changeField(panel().querySelector("textarea"), "");
    await vi.waitFor(() => expect(panel().textContent).toContain("prompt must be between 1 and 4000 characters"));
    await openBuilder(panel().querySelector('button[data-tool="promptBuilder"]'));
    const prompts = await rollTwo();
    await generate();
    await vi.waitFor(() => expect(posted("/image/jobs")).toHaveLength(2));
    expect(posted("/image/jobs").map((job) => job.prompt)).toEqual(prompts);
  });

  it("a prompt the check refuses fails only as its own entry, with its reason", async () => {
    await renderApp();
    await navigate("Video");
    const studio = () => container.querySelector(".video-studio");
    await openBuilder(studio().querySelector('button[data-tool="promptBuilder"]'));
    const prompts = await rollTwo();
    promptRule(prompts[1]);
    await generate();
    await vi.waitFor(() => expect(studio().querySelector(".prompt-batch-status").textContent).toContain("1 failed"));
    expect(posted("/video/jobs").map((job) => job.prompt)).toEqual([prompts[0]]);
    expect(studio().querySelector(".prompt-batch-status").textContent).toContain("First enqueue error: This prompt is too long for the model.");
  });
});

// PR #3658 review: App keeps the launch a studio opened the builder with, while the studio goes on
// rendering underneath. A builder opened while the studio's last batch was still queueing must start
// its batch once that run has finished queueing, without being reopened: the return reaches the
// studio as it is then, not as it was when the builder opened.
describe("Batch Roulette started after the studio's previous batch finished queueing", () => {
  const cases = [
    { label: "Video Studio", open: () => navigate("Video"), scope: () => container.querySelector(".video-studio"), suffix: "/video/jobs" },
    {
      label: "Simple Video Studio",
      open: async () => {
        await switchToSimple();
        await navigate("Video");
      },
      scope: () => container.querySelector(".su-root"),
      suffix: "/video/jobs",
    },
    {
      label: "Character Studio (Test)",
      open: async () => {
        await navigate("Characters");
        await click(container.querySelector("#character-tab-test"));
      },
      scope: () => container.querySelector("#character-panel-test"),
      suffix: "/test-jobs",
    },
    {
      label: "Simple Image Studio",
      open: async () => {
        await switchToSimple();
        await navigate("Image");
      },
      scope: () => container.querySelector(".su-root"),
      suffix: "/image/jobs",
    },
  ];
  for (const { label, open, scope, suffix } of cases) {
    it(`${label}: Generate in a builder opened while the last batch was queueing starts the new batch`, async () => {
      let release;
      const hold = new Promise((resolve) => { release = resolve; });
      const fallback = globalThis.fetch.getMockImplementation();
      globalThis.fetch.mockImplementation(async (url, options = {}) => {
        if (new URL(url).pathname.endsWith(suffix) && options.method === "POST") await hold;
        return fallback(url, options);
      });
      await renderApp();
      await open();
      await openBuilder(scope().querySelector('button[data-tool="promptBuilder"]'));
      await rollFour();
      await generate();

      // The job API has not answered: the studio shows the first batch queueing when the builder opens.
      await vi.waitFor(() => expect(scope().querySelector(".prompt-batch-status").textContent).toContain("Batch Roulette: Processed 0/4"));
      await openBuilder(scope().querySelector('button[data-tool="promptBuilder"]'));
      await click(buttonByText(builder(), "Batch Roulette"));
      await click(buttonByText(builder(), "Roll batch"));
      const prompts = listed();
      expect(prompts).toHaveLength(4);
      expect(generateButton().disabled).toBe(true);

      // The first batch finishes queueing while the builder stays open.
      release();
      await vi.waitFor(() => expect(posted(suffix)).toHaveLength(4));
      await vi.waitFor(() => expect(generateButton().disabled).toBe(false));
      await generate();

      await vi.waitFor(() => expect(posted(suffix)).toHaveLength(8));
      expect(posted(suffix).slice(4).map((job) => job.prompt)).toEqual(prompts);
      expect(scope().textContent).not.toContain("did not start");
    });
  }
});
