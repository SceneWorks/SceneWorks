import { act } from "react";
import { createRoot } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { withImageStudioContext, settle } from "./main.testSupport.jsx";
import { openSettingsTab } from "./screens/imageStudio/studioTestUtils.js";
import { STYLE_GROUPS, styleTextForId } from "./data/styleCatalog.js";
import { loadStyleHints, styleHintForId } from "./data/styleHints.js";
import { recipeToStudioPatch } from "./screens/imageStudio/recipeToStudioPatch.js";

// sc-13131 — End-to-end wiring guard for the live Style preview. Renders the real ImageStudio,
// types a prompt, picks a style through the actual StylePicker, and asserts that the on-screen
// preview text equals the `prompt` the run submits — BYTE-FOR-BYTE. This is the DoD's discriminating
// check: it fails if the preview and the payload ever diverge (e.g. the preview re-derived the
// composition instead of reusing buildJobRequest, or the component mangled the string).
describe("Image Studio — live Style preview parity (sc-13131)", () => {
  let container;
  let root;
  let createImageJob;

  const IMAGE_MODEL = { id: "z_image_turbo", name: "Z-Image", type: "image", family: "z-image" };
  const firstStyle = STYLE_GROUPS[0].styles[0]; // { id: "ghibli-style", name: "Ghibli Style", ... }

  beforeEach(() => {
    global.IS_REACT_ACT_ENVIRONMENT = true;
    window.localStorage.clear();
    container = document.createElement("div");
    document.body.appendChild(container);
    createImageJob = vi.fn(() => Promise.resolve({ id: "image-job-1" }));
  });

  afterEach(() => {
    act(() => {
      root?.unmount();
    });
    container.remove();
    vi.restoreAllMocks();
  });

  async function renderStudio(model = IMAGE_MODEL) {
    root = createRoot(container);
    await act(async () => {
      root.render(
        withImageStudioContext({
          activeProject: { id: "project-1", name: "Noir" },
          assets: [],
          characters: [],
          createImageJob,
          deleteAsset: () => {},
          purgeAsset: () => {},
          gpuOptions: ["auto"],
          imageModels: [model],
          latestAssets: [],
          localJobs: [],
          loras: [],
          onPreview: () => {},
          requestedGpu: "auto",
          selectedAsset: null,
          setRequestedGpu: () => {},
          updateAssetStatus: () => {},
        }),
      );
    });
    await settle();
    // The Style axis, its composed-prompt preview and the preset stack live in the Style & look
    // settings tab.
    await openSettingsTab("Style");
    await settle();
  }

  async function typePrompt(value) {
    const textarea = document.body.querySelector('textarea[aria-label="Prompt"]');
    const setter = Object.getOwnPropertyDescriptor(window.HTMLTextAreaElement.prototype, "value").set;
    await act(async () => {
      setter.call(textarea, value);
      textarea.dispatchEvent(new Event("input", { bubbles: true }));
    });
    await settle();
  }

  // sc-13171: the picker is a two-level cascade — open it, drill into the style's group, then pick
  // the sub-style. We resolve the owning group from the shipped catalog so the flow mirrors a user.
  // The menu opens at level 1 (group list), or jumps straight to level 2 when a style is already
  // selected (the studio saved-state persists styleId), so normalize back to level 1 first.
  async function selectStyle(name) {
    const owningGroup = STYLE_GROUPS.find((group) => group.styles.some((style) => style.name === name));
    await act(async () => {
      document.body.querySelector('button[aria-label="Style"]').click();
    });
    await settle();
    const back = document.body.querySelector(".style-picker-back");
    if (back) {
      await act(async () => {
        back.click();
      });
      await settle();
    }
    const groupNav = document.body.querySelector(`button[title="Browse ${owningGroup.name} styles"]`);
    await act(async () => {
      groupNav.click();
    });
    await settle();
    const option = [...document.body.querySelectorAll('[role="option"]')].find(
      (button) => button.textContent.trim() === name,
    );
    await act(async () => {
      option.click();
    });
    await settle();
  }

  const previewText = () =>
    document.body.querySelector('[data-testid="styled-prompt-preview"] .preset-stack-prompt p')?.textContent;

  async function submitAndReadPayloadPrompt() {
    await act(async () => {
      document.body.querySelector(".image-studio form").requestSubmit();
    });
    await settle();
    expect(createImageJob).toHaveBeenCalledTimes(1);
    return createImageJob.mock.calls[0][0].prompt;
  }

  it("shows no style preview until a style is selected, then submits the plain prompt", async () => {
    await renderStudio();
    await typePrompt("a fox in the snow");
    // No style yet → the affordance is hidden (nothing extra to preview).
    expect(document.body.querySelector('[data-testid="styled-prompt-preview"]')).toBeNull();
    const submittedPrompt = await submitAndReadPayloadPrompt();
    expect(submittedPrompt).toBe("a fox in the snow");
  });

  it("previewed prompt equals the submitted prompt byte-for-byte for a selected style", async () => {
    await renderStudio();
    await typePrompt("a fox in the snow");
    await selectStyle(firstStyle.name);

    const shown = previewText();
    expect(shown).toContain("Description: a fox in the snow");
    expect(shown).toContain("\nStyle: ");

    const submittedPrompt = await submitAndReadPayloadPrompt();
    // The DoD: what the user SEES is exactly what is SENT.
    expect(shown).toBe(submittedPrompt);
  });

  it("swaps the suggestion pills for a single tailored style hint when a style is selected (sc-13366)", async () => {
    await renderStudio();
    // No style yet → the usual multi-pill scene-suggestion row.
    const before = [...document.body.querySelectorAll(".suggestion-row .suggestion")];
    expect(before.length).toBeGreaterThan(1);

    await selectStyle(firstStyle.name);
    await act(async () => { await loadStyleHints(); });

    // Style selected → exactly ONE pill, carrying that style's tailored subject prompt.
    const after = [...document.body.querySelectorAll(".suggestion-row .suggestion")];
    expect(after).toHaveLength(1);
    const hint = styleHintForId(firstStyle.id);
    expect(hint).toEqual(expect.any(String));
    expect(after[0].textContent).toContain(hint);

    // Clicking the hint fills the prompt box (same as any suggestion chip).
    await act(async () => {
      after[0].click();
    });
    await settle();
    expect(document.body.querySelector('textarea[aria-label="Prompt"]').value).toBe(hint);
  });

  it("runs a styled batch, shortening only the over-cap items and naming them first", async () => {
    const longPrompt = "x".repeat(3500);
    window.localStorage.setItem(
      "sceneworks-studio-image-project-1",
      JSON.stringify({ batchMode: true, batchPromptsText: `${longPrompt}\nshort\n${longPrompt}` }),
    );
    await renderStudio();
    await selectStyle(firstStyle.name);

    const note = [...document.body.querySelectorAll(".batch-hint")].find((node) =>
      node.textContent.includes("end cut off"),
    );
    expect(note?.textContent).toMatch(/^Batch items 1, 3 are longer than .* \(4,000 characters\)/);

    const run = [...document.body.querySelectorAll("button")].find((button) => button.textContent.includes("Run batch"));
    await act(async () => {
      run.click();
    });
    await settle();

    await vi.waitFor(() => expect(createImageJob).toHaveBeenCalledTimes(3));
    const prompts = createImageJob.mock.calls.map(([request]) => request.prompt);
    expect(prompts).toHaveLength(3);
    expect(prompts.map((prompt) => [...prompt].length)).toEqual([4000, expect.any(Number), 4000]);
    expect(prompts[1]).toContain("short");
  });

  it("updates live as the prompt changes, staying equal to the payload", async () => {
    await renderStudio();
    await typePrompt("a fox in the snow");
    await selectStyle(firstStyle.name);
    const first = previewText();

    await typePrompt("a wolf on a ridge at dusk");
    const second = previewText();
    expect(second).not.toBe(first);
    expect(second).toContain("Description: a wolf on a ridge at dusk");

    const submittedPrompt = await submitAndReadPayloadPrompt();
    expect(second).toBe(submittedPrompt);
  });

  it("MERGE case: the user's own Style: line is visible in the preview and matches the payload", async () => {
    await renderStudio();
    await typePrompt("Style: neon rimlight\na fox in the snow");
    await selectStyle(firstStyle.name);

    const shown = previewText();
    // Catalog style leads, the user's own style words merge after ", " in the same Style block.
    expect(shown).toContain(", neon rimlight");
    expect(shown).toContain("Subject: a fox in the snow");

    const submittedPrompt = await submitAndReadPayloadPrompt();
    expect(shown).toBe(submittedPrompt);
  });

  // Booru-tag models (`captionStyle: "tags"`) take comma-separated tags, so the prose Style catalog
  // is hidden for them. The gate is DERIVED from the model, not a state clear — which is what lets it
  // cover a persisted/replayed styleId, the path a [model]-effect clear would miss entirely.
  describe("tag-convention models", () => {
    const TAG_MODEL = {
      id: "anima_base",
      name: "Anima",
      type: "image",
      family: "anima",
      captionStyle: "tags",
    };
    const TAGS = "1girl, solo, pink hair, detailed background";
    const styleAxis = () => document.body.querySelector(".style-axis-catalog");

    // Seed the studio's persisted state with a style already picked, as if the user chose one on a
    // prose model and then switched. This is the hole a picker-only gate would leave open.
    function seedPersistedStyle() {
      window.localStorage.setItem(
        "sceneworks-studio-image-project-1",
        JSON.stringify({ styleId: firstStyle.id, prompt: TAGS }),
      );
    }

    it("hides the Style picker entirely", async () => {
      await renderStudio(TAG_MODEL);
      expect(styleAxis()).toBeNull();
      expect(document.body.querySelector('button[aria-label="Style"]')).toBeNull();
      // The rest of the style row (the model's own Style presets) is untouched.
      expect(document.body.querySelector(".style-axis-presets")).toBeTruthy();
    });

    it("does not compose a PERSISTED style into the submitted prompt", async () => {
      seedPersistedStyle();
      await renderStudio(TAG_MODEL);
      // Hidden, and — the part that matters — inert: the tags go out exactly as typed.
      expect(styleAxis()).toBeNull();
      expect(document.body.querySelector('[data-testid="styled-prompt-preview"]')).toBeNull();
      const submittedPrompt = await submitAndReadPayloadPrompt();
      expect(submittedPrompt).toBe(TAGS);
      expect(submittedPrompt).not.toContain("Style:");
      expect(submittedPrompt).not.toContain("Description:");
    });

    it("the SAME persisted style still composes on a prose model (proves the gate is what suppressed it)", async () => {
      // Discriminator for the test above: without this, a broken seed would make it pass vacuously.
      seedPersistedStyle();
      await renderStudio();
      expect(styleAxis()).toBeTruthy();
      const submittedPrompt = await submitAndReadPayloadPrompt();
      expect(submittedPrompt).toBe(`Description: ${TAGS}\nStyle: ${styleTextForId(firstStyle.id)}`);
    });

    it("keeps the style-hint suggestion pill off, so no prose hint leaks in", async () => {
      // The pill swap is driven by the same gated id; a stale style would otherwise offer a prose
      // subject prompt on a model that wants tags.
      seedPersistedStyle();
      await renderStudio(TAG_MODEL);
      await act(async () => { await loadStyleHints(); });
      const hint = styleHintForId(firstStyle.id);
      expect(hint).toEqual(expect.any(String));
      const pills = [...document.body.querySelectorAll(".suggestion-row .suggestion")];
      expect(pills.some((pill) => pill.textContent.includes(hint))).toBe(false);
      expect(pills.length).toBeGreaterThan(1);
    });
  });
  it.each(["z_image_turbo", "krea_2_turbo"])("keeps appearance available on %s despite inactive MOSS edit inputs", async (id) => {
    window.localStorage.setItem("sceneworks-studio-image-project-1", JSON.stringify({
      mossImageAdvanced: { positive: { assetId: "embedding" }, negative: { assetId: "negative" }, negativePrompts: ["edit-only"] },
    }));
    await renderStudio({ ...IMAGE_MODEL, id });
    for (const label of ["Camera", "Film", "Looks", "Lighting"]) {
      expect(container.querySelector(`button[aria-label="${label}"]`)).toBeTruthy();
    }
  });

  it("replays a native text-to-image appearance batch from authored rows exactly once", async () => {
    const model = { ...IMAGE_MODEL, image: { maxPromptBatchImages: 2 } };
    const authored = ["a fox", "a cat"];
    window.localStorage.setItem("sceneworks-studio-image-project-1", JSON.stringify({
      count: 1, batchMode: true, batchPromptsText: authored.join("\n"), appearance: { film: "film-kodak-portra-400", looks: ["look-moody-dark"] },
    }));
    await renderStudio(model);
    async function runBatch() {
      const run = [...container.querySelectorAll("button")].find((button) => button.textContent.includes("Run batch"));
      await act(async () => run.click());
      await settle();
      return createImageJob.mock.calls.at(-1)[0];
    }
    const original = await runBatch();
    expect(original.prompts).toHaveLength(2);
    expect(original.advanced.appearancePromptBatch).toEqual(authored);
    expect(original.prompts.every((prompt) => prompt.includes("Film:") && prompt.includes("Look:"))).toBe(true);
    const { values } = recipeToStudioPatch({ view: "Image", recipe: {
      model: model.id, mode: "text_to_image", prompt: original.prompt,
      rawAdapterSettings: { ...original.advanced, promptBatch: original.prompts }, normalizedSettings: { count: original.count },
    } }, { model: model.id, advancedDefaultsModel: model.id, mossEditActive: false, recipeMode: () => "text_to_image" });
    expect(values.batchPromptsText).toBe(authored.join("\n"));
    await act(async () => root.unmount());
    window.localStorage.setItem("sceneworks-studio-image-project-1", JSON.stringify(values));
    await renderStudio(model);
    const replay = await runBatch();
    expect(replay.prompts).toEqual(original.prompts);
    expect(replay.advanced.appearancePromptBatch).toEqual(authored);
  });

  it("Appearance selections preview and submit exactly once, including multiple Looks", async () => {
    await renderStudio();
    await typePrompt("Subject: a fox\nCamera: 50mm\nAction: running");
    async function recipe(label, name) {
      await act(async () => container.querySelector(`button[aria-label="${label}"]`).click());
      const search = container.querySelector('input[type="search"]');
      await act(async () => {
        Object.getOwnPropertyDescriptor(window.HTMLInputElement.prototype, "value").set.call(search, name);
        search.dispatchEvent(new Event("input", { bubbles: true }));
      });
      const option = [...container.querySelectorAll(".appearance-option")].find((item) => item.querySelector("strong")?.textContent === name);
      expect(option).toBeTruthy();
      await act(async () => option.querySelector("input").click());
      if (label === "Looks") await act(async () => [...container.querySelectorAll("button")].find((button) => button.textContent === "Done").click());
    }
    await recipe("Camera", "Disposable");
    await recipe("Film", "Kodak Portra 400");
    await recipe("Looks", "Warm golden");
    await recipe("Looks", "Matte faded film");
    await recipe("Lighting", "Golden hour");
    const shown = previewText();
    expect(shown).toContain("Subject: a fox");
    expect(shown).toContain("Action: running");
    expect(shown.match(/^Camera:/gm)).toHaveLength(1);
    expect(shown).toContain(", 50mm");
    expect(shown).toContain("Film:");
    expect(shown).toContain("Look:");
    expect(shown).toContain("Lighting:");
    expect(shown).not.toContain("Style:");
    const submittedPrompt = await submitAndReadPayloadPrompt();
    expect(submittedPrompt).toBe(shown);
    const payload = createImageJob.mock.calls.at(-1)[0];
    expect(payload.appearance.looks).toHaveLength(2);
    expect(payload.advanced.appearancePrompt).toBe("Subject: a fox\nCamera: 50mm\nAction: running");
    expect(payload.advanced.appearance).toEqual(payload.appearance);
    expect(payload.presetPromptResolvedClientSide).toBe(true);
  });

});
