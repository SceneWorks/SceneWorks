import React, { act } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { App } from "./App.jsx";
import { resetAccessTokenForTests } from "./accessToken.js";
import { changeField, FakeEventSource, response, settle } from "./main.testSupport.jsx";
import { click, mountRoot, unmountRoot } from "./testUtils/dom.js";
import { writeWorkflowEmbedNoticeSeen } from "./workflowEmbed.js";

// SW-7474: the Prompt Builder writes the target model's format, sends the picked options' negative
// phrases to the studio's negative prompt box, and meters the prompt against the model's limit,
// driven through the real App and studios. The catalog is a small fixture whose options carry
// negative phrases (the shipped catalog's authored options have none yet).
vi.mock("./screens/promptBuilder/catalog.js", async (importOriginal) => {
  const actual = await importOriginal();
  const variant = (noun, extra) => ({ phrase: `a ${noun} ${extra}`, tag: `${noun}, ${extra}`, negative: `${noun} blur` });
  return {
    ...actual,
    PROMPT_BUILDER_CATALOG: actual.resolvePromptBuilderCatalog({
      schemaVersion: 1,
      steps: [
        {
          id: "subject",
          title: "Subject",
          categories: [
            {
              id: "subject-age",
              title: "Age",
              selection: "single",
              subjectVariants: true,
              options: [
                {
                  id: "age-thirties",
                  title: "Thirties",
                  variants: { man: variant("man", "in his thirties"), woman: variant("woman", "in her thirties"), person: variant("person", "in their thirties") },
                },
              ],
            },
          ],
        },
        {
          id: "environment",
          title: "Environment",
          categories: [
            {
              id: "environment-setting",
              title: "Setting",
              selection: "single",
              options: [
                { id: "setting-pier", title: "Pier", phrase: "on a wooden pier", tag: "pier", negative: "crowds" },
                { id: "setting-dock", title: "Dock", phrase: "on a dock", tag: "dock" },
                { id: "setting-long", title: "Long", phrase: "x".repeat(4100), tag: "long" },
              ],
            },
          ],
        },
      ],
    }),
  };
});

let root;
let container;

const MODELS = {
  prose: { id: "z_image_turbo", name: "Z-Image", type: "image", family: "z-image" },
  tags: { id: "anima", name: "Anima", type: "image", family: "anima", captionStyle: "tags" },
  structured: { id: "ideogram_4", name: "Ideogram 4", type: "image", family: "ideogram", structuredPrompt: true },
  video: { id: "wan_t2v", name: "Wan T2V", type: "video", capabilities: ["text_to_video"], limits: { durations: [4], fps: [24], resolutions: ["1280x720"] } },
};

function mockFetch(models) {
  vi.stubGlobal("fetch", vi.fn(async (url) => {
    const path = new URL(url).pathname;
    if (path.endsWith("/health")) return response({ status: "ok" });
    if (path.endsWith("/access")) return response({ authRequired: false });
    if (path.endsWith("/projects")) return response([{ id: "project-1", name: "Noir" }]);
    if (path.endsWith("/ui-preferences")) return response({ simpleUi: false });
    if (path.endsWith("/jobs/events/ticket")) return response({ ticket: "ticket" });
    if (path.endsWith("/models")) return response(models);
    return response([]);
  }));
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
});

afterEach(() => {
  resetAccessTokenForTests();
  unmountRoot(root, container);
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

const builder = () => document.querySelector('.prompt-builder[role="dialog"]');
const buttonByText = (scope, text) => [...scope.querySelectorAll("button")].find((button) => button.textContent.trim() === text);
const textareaByValue = (value) => [...container.querySelectorAll("textarea")].find((textarea) => textarea.value === value);

async function openStudio(models, label) {
  mockFetch(models);
  await act(async () => root.render(<App />));
  await settle();
  await click([...container.querySelectorAll(".nav-item")].find((button) => button.textContent === label));
  await settle({ lazy: true });
}

async function openBuilder() {
  await click(container.querySelector('button[data-tool="promptBuilder"]'));
  await settle({ lazy: true });
  expect(builder()).not.toBeNull();
}

// Reopening for the same studio restores the last build (SW-7477); Clear all starts a new one.
async function openNewBuild() {
  await openBuilder();
  const clearAll = buttonByText(builder(), "Clear all");
  if (!clearAll.disabled) await click(clearAll);
}

async function pickTile(title, step) {
  if (step) await click([...builder().querySelectorAll('[role="tab"]')].find((tab) => tab.textContent.includes(step)));
  await click([...builder().querySelectorAll(".prompt-builder-tile")].find((button) => button.textContent.trim() === title));
}

async function returnWith(action) {
  await click(buttonByText(builder(), action));
  await settle({ lazy: true });
  expect(builder()).toBeNull();
}

async function openSettingsTab(label) {
  await click([...container.querySelectorAll('[role="tab"]')].find((tab) => tab.textContent.startsWith(label)));
}

const output = () => builder().querySelector(".prompt-builder-output");

describe("Batch Roulette in the target model's format (SW-7478 with SW-7474)", () => {
  let savedBatches;
  let imageJobs;
  // The fixture's fetch plus saving prompt batches and queueing image jobs.
  function batchFetch(models) {
    mockFetch(models);
    savedBatches = [];
    imageJobs = [];
    const fallback = globalThis.fetch.getMockImplementation();
    globalThis.fetch.mockImplementation(async (url, options = {}) => {
      const path = new URL(url).pathname;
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
      return fallback(url, options);
    });
  }

  // Pick Thirties and `setting`, pin both steps, and roll a batch of two: every entry is that build.
  async function rollPinned(setting) {
    await click(container.querySelector(".batch-toggle"));
    await openBuilder();
    await pickTile("Thirties");
    await pickTile(setting, "Environment");
    await click(builder().querySelector('button[aria-label="Pin Subject step"]'));
    await click(builder().querySelector('button[aria-label="Pin Environment step"]'));
    await click(buttonByText(builder(), "Batch Roulette"));
    const count = builder().querySelector("#prompt-builder-batch-count");
    await changeField(count, "2");
    await click(buttonByText(builder(), "Roll batch"));
    return [...builder().querySelectorAll(".prompt-builder-batch-list li")];
  }

  const generate = async () => {
    await click([...builder().querySelectorAll(".prompt-builder-batch button")].find((button) => button.textContent.startsWith("Generate")));
    await settle({ lazy: true });
  };

  it("adds the entries' negative phrases to the model's default negative prompt, and each job sends it", async () => {
    batchFetch([{ ...MODELS.prose, ui: { defaultNegativePrompt: "lowres, bad anatomy" } }]);
    await act(async () => root.render(<App />));
    await settle();
    await click([...container.querySelectorAll(".nav-item")].find((button) => button.textContent === "Image"));
    await settle({ lazy: true });
    await rollPinned("Pier");
    await generate();
    expect(builder()).toBeNull();
    await vi.waitFor(() => expect(imageJobs).toHaveLength(2));
    for (const job of imageJobs) {
      expect(job.prompt).toBe("a person in their thirties, on a wooden pier");
      expect(job.negativePrompt).toBe("lowres, bad anatomy, person blur, crowds");
    }
  });

  it("warns on each entry past the model's limit", async () => {
    batchFetch([MODELS.prose]);
    await act(async () => root.render(<App />));
    await settle();
    await click([...container.querySelectorAll(".nav-item")].find((button) => button.textContent === "Image"));
    await settle({ lazy: true });
    const items = await rollPinned("Long");
    expect(items).toHaveLength(2);
    for (const item of items) {
      expect(item.querySelector(".prompt-builder-batch-over").textContent)
        .toMatch(/4,128 characters, over the model's limit of 4,000: Image Studio cuts the end off\./);
    }
  });

  it("keeps a structured model's directive lines as one multi-line prompt per entry in the batch list", async () => {
    batchFetch([MODELS.structured]);
    await act(async () => root.render(<App />));
    await settle();
    await click([...container.querySelectorAll(".nav-item")].find((button) => button.textContent === "Image"));
    await settle({ lazy: true });
    await rollPinned("Pier");
    await generate();
    const entry = "Subject: a person in their thirties\nEnvironment: on a wooden pier";
    expect(savedBatches[0].prompts).toEqual([entry, entry]);
    expect(container.querySelector('textarea[aria-label="Batch prompts"]').value).toBe(`${entry}\n---\n${entry}`);
  });
});

describe("Prompt Builder output per model (SW-7474 AC1)", () => {
  it("returns comma-joined phrases for a natural-language model", async () => {
    await openStudio([MODELS.prose], "Image");
    await openBuilder();
    await pickTile("Thirties");
    await pickTile("Pier", "Environment");
    expect(output().querySelector(".prompt-builder-output-text").textContent).toBe("a person in their thirties, on a wooden pier");
    await returnWith("Replace prompt");
    expect(container.querySelector('textarea[aria-label="Prompt"]').value).toBe("a person in their thirties, on a wooden pier");
  });

  it("returns each option's tag form for a tag-style model", async () => {
    await openStudio([MODELS.tags], "Image");
    await openBuilder();
    await pickTile("Thirties");
    await pickTile("Pier", "Environment");
    expect(output().textContent).toContain("Tags for a tag-trained model");
    await returnWith("Replace prompt");
    expect(container.querySelector('textarea[aria-label="Prompt"]').value).toBe("person, in their thirties, pier");
  });

  it("shows the button for a structured-prompt model and returns directive lines into its plain-text tab", async () => {
    await openStudio([MODELS.structured], "Image");
    expect(container.querySelector('textarea[aria-label="Plain prompt"]')).toBeNull();
    await openBuilder();
    await pickTile("Thirties");
    await pickTile("Pier", "Environment");
    expect(output().textContent).toContain("Directive lines for a structured-prompt model");
    await returnWith("Replace prompt");
    // The plain-text tab is the box the prompt fills, so the studio shows it.
    expect(container.querySelector('textarea[aria-label="Plain prompt"]').value).toBe(
      "Subject: a person in their thirties\nEnvironment: on a wooden pier",
    );
    // An empty structured caption is nothing to lose: the switch is silent.
    expect(container.textContent).not.toContain("Generate will use the Prompt Builder prompt");

    // Append adds directive lines on their own line.
    await openNewBuild();
    await pickTile("Dock", "Environment");
    await returnWith("Append to prompt");
    expect(container.querySelector('textarea[aria-label="Plain prompt"]').value).toBe(
      "Subject: a person in their thirties\nEnvironment: on a wooden pier\nEnvironment: on a dock",
    );
  });

  it("still switches to the plain-text tab over a written structured caption, and says Generate will use the builder's prompt", async () => {
    await openStudio([MODELS.structured], "Image");
    await changeField(container.querySelector('input[placeholder="One sentence summarizing the whole image"]'), "a lighthouse at dusk");
    await openBuilder();
    await pickTile("Pier", "Environment");
    await returnWith("Replace prompt");
    expect(container.querySelector('textarea[aria-label="Plain prompt"]').value).toBe("Environment: on a wooden pier");
    const notice = [...container.querySelectorAll('[role="status"]')].find((node) => node.textContent.includes("Prompt Builder prompt"));
    expect(notice?.textContent).toBe(
      "Generate will use the Prompt Builder prompt in Plain text, not the structured caption in the Builder tab.",
    );
  });
});

describe("Prompt Builder negative phrases (SW-7474 AC2)", () => {
  // Replace replaces the positive prompt only: in Replace and Append alike the builder's negative
  // phrases are added to the effective negative prompt (the model's default while untouched, else
  // the user's text), a phrase already there is not repeated, and the default is never dropped.
  it("Advanced Image Studio: adds the negative phrases to the model's default negative prompt or the user's text", async () => {
    await openStudio([{ ...MODELS.prose, ui: { defaultNegativePrompt: "lowres, bad anatomy" } }], "Image");
    await openSettingsTab("Sampling");
    expect(textareaByValue("lowres, bad anatomy")).toBeTruthy();
    await openBuilder();
    await pickTile("Thirties");
    await pickTile("Pier", "Environment");
    expect(output().querySelector(".prompt-builder-output-negative").textContent).toBe("Negative prompt: person blur, crowds");
    await returnWith("Replace prompt");
    expect(container.querySelector('textarea[aria-label="Prompt"]').value).toBe("a person in their thirties, on a wooden pier");
    expect(textareaByValue("lowres, bad anatomy, person blur, crowds")).toBeTruthy();

    await openNewBuild();
    await pickTile("Thirties");
    await returnWith("Append to prompt");
    expect(textareaByValue("lowres, bad anatomy, person blur, crowds")).toBeTruthy();
    expect(container.querySelector('textarea[aria-label="Prompt"]').value).toBe("a person in their thirties, on a wooden pier, a person in their thirties");

    await changeField(textareaByValue("lowres, bad anatomy, person blur, crowds"), "grain");
    await openNewBuild();
    await pickTile("Pier", "Environment");
    await returnWith("Replace prompt");
    expect(textareaByValue("grain, crowds")).toBeTruthy();
  });

  it("Advanced Video Studio: the negative phrases land in its negative prompt box", async () => {
    await openStudio([MODELS.video], "Video");
    await openBuilder();
    await pickTile("Thirties");
    await pickTile("Pier", "Environment");
    await returnWith("Replace prompt");
    expect(container.querySelector('.video-studio textarea[aria-label="Prompt"]').value).toBe("a person in their thirties, on a wooden pier");
    await openSettingsTab("Sampling");
    expect(textareaByValue("person blur, crowds")).toBeTruthy();
  });
});

describe("Prompt Builder length meter (SW-7474 AC3)", () => {
  it("shows the length against the model's limit and warns once the prompt exceeds it", async () => {
    await openStudio([MODELS.prose], "Image");
    await openBuilder();
    const meter = () => output().querySelector(".prompt-builder-meter");
    const warning = () => output().querySelector(".prompt-builder-meter-warning");
    expect(meter().textContent).toBe("0 / 4,000 characters");
    await pickTile("Pier", "Environment");
    expect(meter().textContent).toBe("16 / 4,000 characters");
    expect(warning().getAttribute("role")).toBe("status");
    expect(warning().textContent).toBe("");

    await pickTile("Long");
    expect(meter().textContent).toBe("4,100 / 4,000 characters");
    expect(meter().classList.contains("over")).toBe(true);
    expect(warning().textContent).toContain("This prompt is longer than Z-Image accepts (4,000 characters).");
    // The warning never blocks the return.
    expect(buttonByText(builder(), "Replace prompt").disabled).toBe(false);
  });
});

describe("Prompt Builder negative phrases in the Simple shell (SW-7474 AC2)", () => {
  async function openSimple(models) {
    mockFetch(models);
    await act(async () => root.render(<App />));
    await settle();
    await click(buttonByText(container.querySelector(".sidebar-footer"), "Simple"));
    await settle({ lazy: true });
  }

  it("Simple Image Studio writes its negative prompt box", async () => {
    // Simple shows its negative prompt box in the Advanced fold, for a model with native controls.
    await openSimple([{ ...MODELS.prose, limits: { minDimension: 256 } }, MODELS.video]);
    await openBuilder();
    await pickTile("Thirties");
    await pickTile("Pier", "Environment");
    await returnWith("Replace prompt");
    expect(container.querySelector("#su-image-prompt").value).toBe("a person in their thirties, on a wooden pier");
    expect(container.querySelector("#su-image-negative")?.value).toBe("person blur, crowds");
  });
});

describe("Prompt Builder from the main navigation (SW-7474)", () => {
  it("formats for the picked model and lands directive lines in Image Studio's plain-text tab", async () => {
    mockFetch([MODELS.prose, MODELS.structured]);
    await act(async () => root.render(<App />));
    await settle();
    await click([...container.querySelectorAll(".nav-item")].find((button) => button.textContent === "Prompt Builder"));
    await settle({ lazy: true });
    const picker = document.querySelector(".prompt-builder-target[role='dialog']");
    await click([...picker.querySelectorAll('input[type="radio"]')].find((input) => input.parentElement.textContent.trim() === "Image Studio"));
    await changeField(picker.querySelector("select"), "ideogram_4");
    await click(buttonByText(picker, "Open Prompt Builder"));
    await settle({ lazy: true });
    expect(builder().querySelector(".prompt-builder-heading p").textContent).toBe("For Image Studio · Ideogram 4");

    await pickTile("Thirties");
    await pickTile("Pier", "Environment");
    await returnWith("Replace prompt");
    expect(container.querySelector('textarea[aria-label="Plain prompt"]').value).toBe(
      "Subject: a person in their thirties\nEnvironment: on a wooden pier",
    );
  });

  // The return switches Image Studio to the picked model before it writes, so the negative phrases
  // join the PICKED model's default, not the default of the model Image Studio had before.
  const PROSE_DEFAULT = { ...MODELS.prose, ui: { defaultNegativePrompt: "lowres, bad anatomy" } };
  const TAGS_DEFAULT = { ...MODELS.tags, ui: { defaultNegativePrompt: "worst quality, watermark" } };
  async function returnFromNavigation(modelId, tiles) {
    mockFetch([PROSE_DEFAULT, TAGS_DEFAULT]);
    await act(async () => root.render(<App />));
    await settle();
    await click([...container.querySelectorAll(".nav-item")].find((button) => button.textContent === "Prompt Builder"));
    await settle({ lazy: true });
    const picker = document.querySelector(".prompt-builder-target[role='dialog']");
    await click([...picker.querySelectorAll('input[type="radio"]')].find((input) => input.parentElement.textContent.trim() === "Image Studio"));
    await changeField(picker.querySelector("select"), modelId);
    await click(buttonByText(picker, "Open Prompt Builder"));
    await settle({ lazy: true });
    for (const [title, step] of tiles) await pickTile(title, step);
    await returnWith("Replace prompt");
    await openSettingsTab("Sampling");
  }

  it("adds the negative phrases to the picked model's default negative prompt", async () => {
    await returnFromNavigation("anima", [["Pier", "Environment"]]);
    expect(container.querySelector('textarea[aria-label="Prompt"]').value).toBe("pier");
    expect(textareaByValue("worst quality, watermark, crowds")).toBeTruthy();
    expect(textareaByValue("lowres, bad anatomy, crowds")).toBeFalsy();
  });

  it("leaves an untouched negative prompt following the model's default when the result has no negatives", async () => {
    await returnFromNavigation("anima", [["Dock", "Environment"]]);
    expect(container.querySelector('textarea[aria-label="Prompt"]').value).toBe("dock");
    expect(textareaByValue("worst quality, watermark")).toBeTruthy();
    // Nothing froze the default into typed text: another model shows its own default.
    await openSettingsTab("Model");
    await changeField([...container.querySelectorAll("select")].find((select) => [...select.options].some((option) => option.value === "z_image_turbo")), "z_image_turbo");
    await openSettingsTab("Sampling");
    expect(textareaByValue("lowres, bad anatomy")).toBeTruthy();
  });
});
