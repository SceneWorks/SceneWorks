import { existsSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import process from "node:process";
import { fileURLToPath } from "node:url";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
vi.mock("../api.js", async (original) => ({
  ...(await original()),
  apiFetch: vi.fn(async (path) => {
    if (String(path).includes("license-acknowledgment")) {
      return { acknowledged: true, required: true };
    }
    if (String(path).includes("score-versions") || String(path).includes("comparisons") || String(path).includes("transcriptions")) {
      return { items: [], versions: [], comparisons: [] };
    }
    return {};
  }),
}));
import { currentCandidate } from "../testUtils/catalogBaseline/candidate.js";
import { change, click, mount, submissionButton } from "../testUtils/catalogBaseline/harness.jsx";
import {
  captureStudioSurface,
  PAT8_STUDIOS_BASE_COMMIT,
  VIDEO_AUDIO_TRAINING_SURFACES,
} from "../testUtils/pat8/captureStudios.jsx";

const HERE = dirname(fileURLToPath(import.meta.url));
const BASELINE_PATH = resolve(HERE, "../testUtils/pat8/videoAudioTrainingBaseline.json");
const UPDATE = process.env.UPDATE_PAT8_BASELINE === "1";

function loadBaseline() {
  if (!existsSync(BASELINE_PATH)) return null;
  return JSON.parse(readFileSync(BASELINE_PATH, "utf8"));
}

beforeEach(() => {
  globalThis.IS_REACT_ACT_ENVIRONMENT = true;
  vi.spyOn(Date, "now").mockReturnValue(1794000000000);
  vi.spyOn(Math, "random").mockReturnValue(0.25);
  vi.stubGlobal("fetch", vi.fn(() => {
    throw new Error("PAT-8 tests must not fetch or execute a model");
  }));
});

afterEach(() => {
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

describe("PAT-8 pre-SW-7041 baseline preservation for Video, Audio, YuE2, Training, and Document studios", () => {
  const baseline = loadBaseline();
  const captured = {};

  it("captures or matches every Video, Audio, YuE2, Training, and Document surface against the pre-SW-7041 baseline", async () => {
    const catalog = currentCandidate();
    for (const surface of VIDEO_AUDIO_TRAINING_SURFACES) {
      const actual = await captureStudioSurface(surface, catalog);
      captured[surface.id] = actual;
      expect(actual.defaultDisclosuresCollapsed, `${surface.id} disclosures must default collapsed`).toBe(true);
      if (!UPDATE && baseline) {
        const expected = baseline.surfaces[surface.id];
        expect(expected, `Missing baseline surface ${surface.id}`).toBeDefined();
        expect(actual.persistenceKey).toBe(expected.persistenceKey);
        expect(actual.defaultPayload).toEqual(expected.defaultPayload);
        expect(actual.mutations).toEqual(expected.mutations);
        expect(Object.keys(actual.sections)).toEqual(Object.keys(expected.sections));
        for (const [sectionName, expectedControls] of Object.entries(expected.sections)) {
          const actualControls = actual.sections[sectionName];
          const sectionLabel = `Section ${sectionName} on ${surface.id}`;
          const addedLabels = sectionName === "Model & output"
            ? surface.id === "video:minimax_h3:linux:t2v" ? ["Continuous video"]
              : surface.model === "ltx_2_3"
                ? ["Continuous video", ...(surface.platform === "macos" ? ["Mute generated audio"] : [])]
                : []
            : [];
          // Verify newly added opt-ins as well as every historical control.
          const isAdded = (control) => addedLabels.includes(control.label);
          expect(actualControls.filter(isAdded), sectionLabel).toEqual(addedLabels.map((label) => ({
            role: "checkbox",
            label,
            value: false,
            disabled: false,
            persistenceKey: expected.persistenceKey,
          })));
          expect(actualControls.filter((control) => !isAdded(control)), sectionLabel)
            .toEqual(expectedControls.filter((control) => !isAdded(control)));
        }
      }
    }
    if (UPDATE) {
      const artifact = {
        baseCommit: PAT8_STUDIOS_BASE_COMMIT,
        surfaces: captured,
      };
      writeFileSync(BASELINE_PATH, `${JSON.stringify(artifact, null, 2)}\n`, "utf8");
    } else {
      expect(baseline).not.toBeNull();
      expect(baseline.baseCommit).toBe(PAT8_STUDIOS_BASE_COMMIT);
    }
  }, 120000);

  it("preserves keyboard accessibility, accessible names, and collapsed disclosures across Video, Audio, Training, and Document", async () => {
    const catalog = currentCandidate();
    for (const surface of [
      { platform: "linux", studio: "video", model: "minimax_h3", mode: "text_to_video" },
      { platform: "linux", studio: "audio", model: "kokoro_82m", mode: "speech" },
      { platform: "linux", studio: "training", model: "iris_3b_generation", mode: "train" },
      { platform: "linux", studio: "document", model: "sensenova_u1_8b_infographic_v3", mode: "interleave" },
    ]) {
      const mounted = await mount(catalog, surface, { advancedOpen: false });
      try {
        for (const details of mounted.container.querySelectorAll("details")) {
          expect(details.open, `${surface.studio} <details> must default collapsed`).toBe(false);
        }
        for (const toggle of mounted.container.querySelectorAll(".advanced-section-toggle")) {
          expect(toggle.getAttribute("aria-expanded")).not.toBe("true");
        }
        const fields = [...mounted.container.querySelectorAll("input,select,textarea")].filter(
          (node) => !node.closest("[hidden]") && node.type !== "hidden" && node.type !== "file",
        );
        expect(fields.length).toBeGreaterThan(0);
        for (const field of fields) {
          const accessibleName =
            field.getAttribute("aria-label") ||
            field.labels?.[0]?.textContent?.trim() ||
            field.closest("label")?.textContent?.trim();
          expect(
            accessibleName,
            `${surface.studio} ${field.tagName}[type=${field.type}] must have an accessible name`,
          ).toBeTruthy();
        }
      } finally {
        await mounted.close();
      }
    }
  });

  it("preserves refusal feedback and aria-invalid validation in Video, Training, and Document studios", async () => {
    const catalog = currentCandidate();

    // Training Studio: clearing Steps triggers aria-invalid + ValidationSummary / disabled submit
    const trainMounted = await mount(catalog, {
      platform: "linux",
      studio: "training",
      model: "z_image_turbo_lora",
      mode: "train",
    }, { advancedOpen: false });
    try {
      const scope = trainMounted.container.querySelector(".training-config-panel") ?? trainMounted.container;
      const datasetSelect = [...scope.querySelectorAll("label")]
        .find((node) => node.textContent.trim().startsWith("Dataset"))
        ?.querySelector("select");
      if (datasetSelect) await change(datasetSelect, "baseline-dataset");

      const stepsInput = [...scope.querySelectorAll('input[type="number"]')].find((node) =>
        node.closest("label")?.textContent?.trim().startsWith("Steps"),
      );
      expect(stepsInput).toBeTruthy();
      await change(stepsInput, "0");
      expect(stepsInput.getAttribute("aria-invalid")).toBe("true");
      const startBtn = submissionButton(scope, "training");
      expect(startBtn?.disabled).toBe(true);
    } finally {
      await trainMounted.close();
    }

    // Video Studio: H3 Veda custom renderer toggles fields and emits advanced.veda on submit
    const videoMounted = await mount(catalog, {
      platform: "linux",
      studio: "video",
      model: "minimax_h3",
      mode: "text_to_video",
    }, { advancedOpen: false });
    try {
      const samplingTab = [...videoMounted.container.querySelectorAll('.studio-settings-tabs [role="tab"]')].find(
        (node) => node.textContent.trim().startsWith("Sampling"),
      );
      expect(samplingTab).toBeTruthy();
      await click(samplingTab);
      const panel = videoMounted.container.querySelector('.studio-settings-tabs [role="tabpanel"]:not([hidden])');
      const vedaToggle = [...(panel?.querySelectorAll('input[type="checkbox"]') ?? [])].find((el) =>
        el.closest("label")?.textContent?.includes("Veda"),
      );
      expect(vedaToggle).toBeTruthy();
      await click(vedaToggle);
      expect(vedaToggle.checked).toBe(true);
      const generatedInput = panel?.querySelector('input[name="generated"]');
      expect(generatedInput).toBeTruthy();
      await change(generatedInput, "85%");
      videoMounted.calls.length = 0;
      await click(submissionButton(videoMounted.container, "video"));
      expect(videoMounted.calls[0]?.payload?.advanced?.veda?.enabled).toBe(true);
      expect(videoMounted.calls[0]?.payload?.advanced?.veda?.generated).toBe("85%");
    } finally {
      await videoMounted.close();
    }

    // Video Studio: restored Veda on a non-H3 model surfaces ValidationSummary refusal and disables submit
    const vedaRefusalMounted = await mount(catalog, {
      platform: "linux",
      studio: "video",
      model: "wan_2_2",
      mode: "text_to_video",
    }, { advancedOpen: false, veda: { enabled: true } });
    try {
      const summary = vedaRefusalMounted.container.querySelector('.validation-chips[aria-label="Generate errors"]');
      expect(summary?.textContent).toContain("Veda requires MiniMax-H3");
      expect(submissionButton(vedaRefusalMounted.container, "video")?.disabled).toBe(true);
    } finally {
      await vedaRefusalMounted.close();
    }

    // Video Studio: Wan Lightning toggle governs Steps (disables manual Steps input)
    const wanMounted = await mount(catalog, {
      platform: "linux",
      studio: "video",
      model: "wan_2_2_t2v_14b",
      mode: "text_to_video",
    }, { advancedOpen: false });
    try {
      const samplingTab = [...wanMounted.container.querySelectorAll('.studio-settings-tabs [role="tab"]')].find(
        (node) => node.textContent.trim().startsWith("Sampling"),
      );
      await click(samplingTab);
      const panel = wanMounted.container.querySelector('.studio-settings-tabs [role="tabpanel"]:not([hidden])');
      const lightningBox = [...(panel?.querySelectorAll('input[type="checkbox"]') ?? [])].find((el) =>
        el.closest("label")?.textContent?.includes("Lightning"),
      );
      const stepsInput = [...(panel?.querySelectorAll('input[type="number"]') ?? [])].find((el) =>
        el.closest("label")?.textContent?.trim().startsWith("Steps"),
      );
      expect(lightningBox && stepsInput).toBeTruthy();
      if (!lightningBox.checked) await click(lightningBox);
      expect(stepsInput.disabled).toBe(true);
      await click(lightningBox);
      expect(stepsInput.disabled).toBe(false);
    } finally {
      await wanMounted.close();
    }

    // Document Studio: collapsed GeneratedOptionDisclosure (variant="section"), omit-when-default
    // systemMessage, and portable refusal wiring (role="alert" + aria-invalid="true" + disabled submit)
    const previousTestServer = globalThis.__sceneworksOptionsTestServer;
    globalThis.__sceneworksOptionsTestServer = async (req) => {
      if (req.kind === "interleave") {
        return req.requests.map((payload) => {
          if (payload.maxImages === 9) {
            return {
              state: "invalid",
              refusal: {
                code: "invalid_generation_option",
                field: "maxImages",
                detail: "[shared request validation] maxImages exceeds studio limit",
                context: {},
              },
              metadataSource: "server",
              liveChecks: "server",
            };
          }
          if (payload.advanced?.systemMessage === "BAD_SYSTEM_PROMPT") {
            return {
              state: "invalid",
              refusal: {
                code: "invalid_generation_option",
                field: "advanced.systemMessage",
                detail: "[shared request validation] systemMessage refused",
                context: {},
              },
              metadataSource: "server",
              liveChecks: "server",
            };
          }
          if (payload.advanced?.imageGuidanceScale === 2.4) {
            return {
              state: "invalid",
              refusal: {
                code: "invalid_generation_option",
                field: "advanced.imageGuidanceScale",
                detail: "[shared request validation] imageGuidanceScale refused",
                context: {},
              },
              metadataSource: "server",
              liveChecks: "server",
            };
          }
          return { state: "valid", resolved: payload, metadataSource: "server", liveChecks: "server" };
        });
      }
      return previousTestServer(req);
    };

    sessionStorage.setItem(
      "sceneworks-page-draft:Document:baseline-project",
      JSON.stringify({ storyboardFrames: [{ id: "frame-0", assetId: "baseline-image", caption: "" }] }),
    );
    const docMounted = await mount(catalog, {
      platform: "linux",
      studio: "document",
      model: "sensenova_u1_8b_infographic_v3",
      mode: "interleave",
    }, { advancedOpen: false });
    try {
      const section = docMounted.container.querySelector("section.advanced-section");
      const toggle = docMounted.container.querySelector(".advanced-section-toggle");
      const caretBtn = docMounted.container.querySelector(".advanced-section-caret-btn");
      expect(section).toBeTruthy();
      expect(toggle).toBeTruthy();
      expect(caretBtn).toBeTruthy();
      expect(toggle.getAttribute("aria-expanded")).toBe("false");
      expect(caretBtn.getAttribute("aria-expanded")).toBe("false");
      expect(section.classList.contains("open")).toBe(false);
      expect(section.querySelector(".advanced-section-body")).toBeNull();

      const promptBox = docMounted.container.querySelector("textarea");
      await change(promptBox, "A lighthouse storyboard");
      await click(submissionButton(docMounted.container, "document"));
      expect(docMounted.calls[0].payload.advanced.systemMessage).toBeUndefined();

      await click(toggle);
      expect(toggle.getAttribute("aria-expanded")).toBe("true");
      expect(caretBtn.getAttribute("aria-expanded")).toBe("true");
      expect(section.classList.contains("open")).toBe(true);
      const systemBox = section.querySelector("textarea");
      expect(systemBox).toBeTruthy();
      await change(systemBox, "Custom concise system prompt");
      docMounted.calls.length = 0;
      await click(submissionButton(docMounted.container, "document"));
      expect(docMounted.calls[0].payload.advanced.systemMessage).toBe("Custom concise system prompt");

      // Refusal on settings-bar GeneratedOptionPanel (interleave.maxImages)
      const maxImagesInput = [...docMounted.container.querySelectorAll('input[type="number"]')].find((node) =>
        node.closest("label")?.textContent?.trim().startsWith("Max images"),
      );
      expect(maxImagesInput).toBeTruthy();
      await change(maxImagesInput, "9");
      expect(maxImagesInput.getAttribute("aria-invalid")).toBe("true");
      expect(docMounted.container.querySelector('[role="alert"]')?.textContent).toContain("maxImages exceeds studio limit");
      expect(submissionButton(docMounted.container, "document")?.disabled).toBe(true);
      await change(maxImagesInput, "6");
      expect(maxImagesInput.getAttribute("aria-invalid")).toBeNull();
      expect(submissionButton(docMounted.container, "document")?.disabled).toBe(false);

      // Refusal on Advanced GeneratedOptionPanel (advanced.systemMessage)
      await change(systemBox, "BAD_SYSTEM_PROMPT");
      expect(systemBox.getAttribute("aria-invalid")).toBe("true");
      expect(docMounted.container.querySelector('[role="alert"]')?.textContent).toContain("systemMessage refused");
      expect(submissionButton(docMounted.container, "document")?.disabled).toBe(true);
      await change(systemBox, "Custom concise system prompt");
      expect(systemBox.getAttribute("aria-invalid")).toBeNull();

      // Refusal on standalone GeneratedOptionControl (advanced.imageGuidanceScale)
      const guidanceSlider = docMounted.container.querySelector('input[type="range"][aria-label="Reference guidance"]');
      expect(guidanceSlider).toBeTruthy();
      await change(guidanceSlider, "2.4");
      expect(guidanceSlider.getAttribute("aria-invalid")).toBe("true");
      expect(docMounted.container.querySelector('[role="alert"]')?.textContent).toContain("imageGuidanceScale refused");
      expect(submissionButton(docMounted.container, "document")?.disabled).toBe(true);
    } finally {
      globalThis.__sceneworksOptionsTestServer = previousTestServer;
      await docMounted.close();
      sessionStorage.clear();
    }
  });
});
