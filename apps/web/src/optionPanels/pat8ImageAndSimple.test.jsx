import { existsSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import process from "node:process";
import { fileURLToPath } from "node:url";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
vi.mock("../api.js", async (original) => ({ ...await original(), apiFetch: vi.fn(async () => ({})) }));
import { currentCandidate } from "../testUtils/catalogBaseline/candidate.js";
import { change, click, mount, submissionButton } from "../testUtils/catalogBaseline/harness.jsx";
import { openSettingsTab, settingsPanel } from "../screens/imageStudio/studioTestUtils.js";
import { captureSurface, IMAGE_AND_SIMPLE_SURFACES, PAT8_BASE_COMMIT } from "../testUtils/pat8/capture.jsx";

const HERE = dirname(fileURLToPath(import.meta.url));
const BASELINE_PATH = resolve(HERE, "../testUtils/pat8/imageAndSimpleBaseline.json");
const UPDATE = process.env.UPDATE_PAT8_BASELINE === "1";

function loadBaseline() {
  if (!existsSync(BASELINE_PATH)) return null;
  return JSON.parse(readFileSync(BASELINE_PATH, "utf8"));
}

beforeEach(() => {
  globalThis.IS_REACT_ACT_ENVIRONMENT = true;
  vi.spyOn(Date, "now").mockReturnValue(1794000000000);
  vi.spyOn(Math, "random").mockReturnValue(0.25);
  vi.stubGlobal("fetch", vi.fn(() => { throw new Error("PAT-8 tests must not fetch or execute a model"); }));
});
afterEach(() => {
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

describe("PAT-8 pre-APP-3 baseline preservation for Image Studio and Simple Studios", () => {
  const baseline = loadBaseline();
  const captured = {};

  it("captures or matches every Image Studio and Simple Studio surface against the pre-APP-3 baseline", async () => {
    const catalog = currentCandidate();
    for (const surface of IMAGE_AND_SIMPLE_SURFACES) {
      const actual = await captureSurface(surface, catalog);
      captured[surface.id] = actual;
      expect(actual.defaultDisclosuresCollapsed).toBe(true);
      if (surface.studio === "simpleAudio") {
        expect(actual.mutations.duration?.emittedDuration).toBeGreaterThan(0);
      }
      if (surface.studio.startsWith("simple")) {
        const labels = actual.tabs.main.map((c) => c.label);
        expect(labels).toContain("Model");
        if (surface.studio === "simpleImage" || surface.studio === "simpleVideo") {
          expect(labels).toContain("Resolution");
        }
        if (surface.model === "kokoro_82m") {
          expect(labels).toContain("Voice");
        }
      }
      if (!UPDATE && baseline) {
        const expected = baseline.surfaces[surface.id];
        expect(expected, `Missing baseline surface ${surface.id}`).toBeDefined();
        expect(actual.persistenceKey).toBe(expected.persistenceKey);
        expect(actual.defaultPayload).toEqual(expected.defaultPayload);
        expect(actual.mutations).toEqual(expected.mutations);
        expect(Object.keys(actual.tabs)).toEqual(Object.keys(expected.tabs));
        for (const [tabName, expectedControls] of Object.entries(expected.tabs)) {
          const actualControls = actual.tabs[tabName];
          expect(actualControls, `Tab ${tabName} on ${surface.id}`).toEqual(expectedControls);
        }
      }
    }
    if (UPDATE) {
      const artifact = {
        baseCommit: PAT8_BASE_COMMIT,
        surfaces: captured,
      };
      writeFileSync(BASELINE_PATH, `${JSON.stringify(artifact, null, 2)}\n`, "utf8");
    } else {
      expect(baseline).not.toBeNull();
      expect(baseline.baseCommit).toBe(PAT8_BASE_COMMIT);
    }
  }, 60000);

  it("preserves declared side effects: PiD <-> Upscale/Hires.fix, Decoder <-> PiD, and MOSS DMD exclusions", async () => {
    const catalog = currentCandidate();
    // 1. Enabling PiD clears decoder back to native and disables Upscale & Hires.fix
    const sdxl = { platform: "linux", studio: "image", model: "sdxl", mode: "text_to_image" };
    const mounted = await mount(catalog, sdxl, { advancedOpen: false });
    try {
      await openSettingsTab("Upscale & finish", mounted.container);
      const panel = settingsPanel(mounted.container);
      const findCheck = (label) =>
        [...panel.querySelectorAll('input[type="checkbox"]')].find((el) =>
          el.closest("label")?.textContent.trim().startsWith(label),
        );
      const pidBox = findCheck("PiD decoder");
      const upscaleBox = findCheck("Upscale");
      const hiresBox = findCheck("Hires.fix");
      expect(pidBox && upscaleBox && hiresBox).toBeTruthy();

      await click(pidBox);
      expect(pidBox.checked).toBe(true);
      expect(upscaleBox.disabled).toBe(true);
      expect(hiresBox.disabled).toBe(true);

      await click(pidBox);
      expect(pidBox.checked).toBe(false);
      expect(upscaleBox.disabled).toBe(false);
      expect(hiresBox.disabled).toBe(false);

      await click(upscaleBox);
      expect(upscaleBox.checked).toBe(true);
      expect(pidBox.disabled).toBe(true);
      await click(hiresBox);
      expect(hiresBox.checked).toBe(true);
      expect(upscaleBox.checked).toBe(false);
    } finally {
      await mounted.close();
    }

    // 2. MOSS 8-step keeps guidance live (CFG 1 is its default, never a lock); only the original
    // DMD sampler, whose fixed step codes have no CFG branch, disables guidance & negative prompt
    const moss = { platform: "linux", studio: "image", model: "moss_image_sft", mode: "text_to_image" };
    const mossMounted = await mount(catalog, moss, { advancedOpen: false });
    try {
      await openSettingsTab("Model", mossMounted.container);
      const accelSelect = [...settingsPanel(mossMounted.container).querySelectorAll("select")].find((el) =>
        el.closest("label")?.textContent.includes("Acceleration"),
      );
      expect(accelSelect).toBeTruthy();
      await change(accelSelect, "turbo8_bf16");
      await openSettingsTab("Sampling", mossMounted.container);
      const labelled = (selector, text) => [...settingsPanel(mossMounted.container).querySelectorAll(selector)].find((el) =>
        el.closest("label")?.textContent.includes(text),
      );
      expect(labelled('input[type="number"]', "Guidance")?.disabled).toBe(false);
      await change(labelled("select", "Sampler"), "default");
      expect(labelled('input[type="number"]', "Guidance")?.disabled).toBe(true);
      expect(labelled("textarea", "Negative prompt")?.disabled).toBe(true);
    } finally {
      await mossMounted.close();
    }
  });

  it("preserves authored vs effective prompt and appearance semantics in Image Studio", async () => {
    const catalog = currentCandidate();
    const row = { platform: "linux", studio: "image", model: "z_image_turbo", mode: "text_to_image" };
    const mounted = await mount(catalog, row, {
      prompt: "A lone lighthouse on cliffs",
      styleId: "photography",
      advancedOpen: false,
    });
    try {
      const submit = submissionButton(mounted.container, "image");
      await click(submit);
      expect(mounted.calls.length).toBeGreaterThan(0);
      const payload = mounted.calls[0].payload;
      // Authored prompt is preserved in advanced.stylePrompt while effective prompt includes style directives
      expect(payload.advanced.styleId).toBe("photography");
      expect(payload.advanced.stylePrompt).toBe("A lone lighthouse on cliffs");
      expect(payload.prompt).toContain("A lone lighthouse on cliffs");
      expect(payload.prompt.length).toBeGreaterThan("A lone lighthouse on cliffs".length);
    } finally {
      await mounted.close();
    }
  });

  it("preserves keyboard accessibility: tabs, labeled inputs, and collapsed default disclosures", async () => {
    const catalog = currentCandidate();
    const row = { platform: "linux", studio: "image", model: "z_image_turbo", mode: "text_to_image" };
    const mounted = await mount(catalog, row, { advancedOpen: false });
    try {
      const tabs = [...mounted.container.querySelectorAll('.image-settings-tabs [role="tab"]')];
      expect(tabs.length).toBeGreaterThan(0);
      // Every tab is keyboard-focusable (native button); non-Model tabs start collapsed
      for (const tab of tabs) {
        expect(tab.tagName).toBe("BUTTON");
        const isDefaultModel = tab.getAttribute("data-tab") === "model";
        expect(tab.getAttribute("aria-expanded")).toBe(isDefaultModel ? "true" : "false");
        expect(tab.getAttribute("aria-selected")).toBe(isDefaultModel ? "true" : "false");
      }
      // Opening Sampling tab reveals labeled inputs with accessible names and collapsed <details> disclosures
      await openSettingsTab("Sampling", mounted.container);
      const panel = settingsPanel(mounted.container);
      for (const details of panel.querySelectorAll("details")) {
        expect(details.open).toBe(false);
      }
      const fields = [...panel.querySelectorAll("input,select,textarea")];
      expect(fields.length).toBeGreaterThan(0);
      for (const field of fields) {
        const accessibleName =
          field.getAttribute("aria-label") ||
          field.labels?.[0]?.textContent?.trim() ||
          field.closest("label")?.textContent?.trim();
        expect(accessibleName, `Control ${field.tagName}[type=${field.type}] must have an accessible name`).toBeTruthy();
      }
    } finally {
      await mounted.close();
    }
  });

  it("preserves SimpleImageStudio collapsed Advanced disclosure, option controls, and emit-when-default rules", async () => {
    const catalog = currentCandidate();
    const row = { platform: "linux", studio: "simpleImage", model: "qwen_image_2_1", mode: "text_to_image" };
    const mounted = await mount(catalog, row, { advancedOpen: false });
    try {
      const details = mounted.container.querySelector("details.su-advanced");
      expect(details).toBeTruthy();
      expect(details.open).toBe(false);

      // Default submit omits untouched advanced overrides (steps / guidance / negativePrompt)
      const submit = submissionButton(mounted.container, "simpleImage");
      await click(submit);
      expect(mounted.calls[0].payload.advanced?.steps).toBeUndefined();

      // Open Advanced disclosure and edit Steps
      await click(details.querySelector("summary"));
      expect(details.open).toBe(true);
      const stepsInput = mounted.container.querySelector("#su-image-steps");
      expect(stepsInput).toBeTruthy();
      await change(stepsInput, "16");

      mounted.calls.length = 0;
      await click(submit);
      expect(mounted.calls[0].payload.advanced?.steps).toBe(16);
    } finally {
      await mounted.close();
    }
  });

  it("preserves SimpleVideoStudio and SimpleAudioStudio generated settings bar controls and payloads", async () => {
    const catalog = currentCandidate();

    // SimpleVideoStudio: changing duration chip updates submitted duration
    const videoRow = { platform: "linux", studio: "simpleVideo", model: "wan_2_2", mode: "text_to_video" };
    const videoMounted = await mount(catalog, videoRow);
    try {
      const chips = videoMounted.container.querySelector('.su-chips[aria-label="Duration"]');
      expect(chips).toBeTruthy();
      const alt = chips.querySelector('[aria-checked="false"]:not(:disabled)');
      expect(alt).toBeTruthy();
      await click(alt);
      await click(submissionButton(videoMounted.container, "simpleVideo"));
      expect(videoMounted.calls[0].payload.model).toBe("wan_2_2");
      expect(videoMounted.calls[0].payload.duration).toBeGreaterThan(0);
    } finally {
      await videoMounted.close();
    }

    // SimpleAudioStudio: speech mode renders Voice SheetSelect via OptionSpec predicate `audio.voices`
    const audioRow = { platform: "linux", studio: "simpleAudio", model: "kokoro_82m", mode: "speech" };
    const audioMounted = await mount(catalog, audioRow);
    try {
      const voiceLabel = [...audioMounted.container.querySelectorAll(".su-field label")].find(
        (el) => el.textContent.trim() === "Voice",
      );
      expect(voiceLabel).toBeTruthy();
      await click(submissionButton(audioMounted.container, "simpleAudio"));
      expect(audioMounted.calls[0].payload.model).toBe("kokoro_82m");
      expect(audioMounted.calls[0].payload.voice).toBeTruthy();
    } finally {
      await audioMounted.close();
    }
  });
});
