// PAT-8 control-inventory and behavioral observation helper for Image Studio and Simple Studios.
// Built directly on `testUtils/catalogBaseline/harness.jsx` so every control is mounted against
// the live catalog projection with real handlers and zero model execution.
import { currentCandidate } from "../catalogBaseline/candidate.js";
import { change, click, controls, mount, submissionButton } from "../catalogBaseline/harness.jsx";
import { openSettingsTab, settingsPanel } from "../../screens/imageStudio/studioTestUtils.js";

export const PAT8_BASE_COMMIT = "9813a8f28afadb64c6fd1add0609aa1a1d475c46";

export const IMAGE_AND_SIMPLE_SURFACES = [
  // Image Studio across distinct capability sets and both backends
  { id: "image:z_image_turbo:linux:t2i", platform: "linux", studio: "image", model: "z_image_turbo", mode: "text_to_image", tabs: ["Model", "Sampling", "Upscale & finish"] },
  { id: "image:z_image_turbo:macos:t2i", platform: "macos", studio: "image", model: "z_image_turbo", mode: "text_to_image", tabs: ["Model", "Sampling", "Upscale & finish"] },
  { id: "image:krea_2_raw:linux:t2i", platform: "linux", studio: "image", model: "krea_2_raw", mode: "text_to_image", tabs: ["Model", "Sampling", "Upscale & finish"] },
  { id: "image:iris_3b:linux:t2i", platform: "linux", studio: "image", model: "iris_3b", mode: "text_to_image", tabs: ["Model", "Sampling"] },
  { id: "image:minimax_h3_image:linux:t2i", platform: "linux", studio: "image", model: "minimax_h3_image", mode: "text_to_image", tabs: ["Model", "Sampling"] },
  { id: "image:moss_image_sft:linux:t2i", platform: "linux", studio: "image", model: "moss_image_sft", mode: "text_to_image", tabs: ["Model", "Sampling"] },
  { id: "image:moss_image_base:linux:edit", platform: "linux", studio: "image", model: "moss_image_base", mode: "edit_image", tabs: ["Model", "Sampling"] },
  { id: "image:qwen_image_2_1:linux:t2i", platform: "linux", studio: "image", model: "qwen_image_2_1", mode: "text_to_image", tabs: ["Model", "Sampling", "Upscale & finish"] },
  { id: "image:flux3_klein:linux:t2i", platform: "linux", studio: "image", model: "flux3_klein", mode: "text_to_image", tabs: ["Model", "Sampling"] },
  { id: "image:sdxl:linux:t2i", platform: "linux", studio: "image", model: "sdxl", mode: "text_to_image", tabs: ["Model", "Sampling", "Upscale & finish"] },
  // Simple Image Studio
  { id: "simpleImage:z_image_turbo:linux:t2i", platform: "linux", studio: "simpleImage", model: "z_image_turbo", mode: "text_to_image" },
  { id: "simpleImage:qwen_image_2_1:linux:t2i", platform: "linux", studio: "simpleImage", model: "qwen_image_2_1", mode: "text_to_image" },
  { id: "simpleImage:iris_3b:linux:t2i", platform: "linux", studio: "simpleImage", model: "iris_3b", mode: "text_to_image" },
  { id: "simpleImage:moss_image_base:linux:edit", platform: "linux", studio: "simpleImage", model: "moss_image_base", mode: "edit_image" },
  // Simple Video Studio
  { id: "simpleVideo:wan_2_2:linux:t2v", platform: "linux", studio: "simpleVideo", model: "wan_2_2", mode: "text_to_video" },
  { id: "simpleVideo:ltx_2_3:macos:i2v", platform: "macos", studio: "simpleVideo", model: "ltx_2_3", mode: "image_to_video" },
  { id: "simpleVideo:minimax_h3:linux:t2v", platform: "linux", studio: "simpleVideo", model: "minimax_h3", mode: "text_to_video" },
  // Simple Audio Studio
  { id: "simpleAudio:acestep_v15_turbo:linux:music", platform: "linux", studio: "simpleAudio", model: "acestep_v15_turbo", mode: "music" },
  { id: "simpleAudio:kokoro_82m:linux:speech", platform: "linux", studio: "simpleAudio", model: "kokoro_82m", mode: "speech" },
  { id: "simpleAudio:moss_sfx_v2:linux:sfx", platform: "linux", studio: "simpleAudio", model: "moss_sfx_v2", mode: "sfx" },
];

function summarizeControl(control) {
  const entry = {
    role: control.role,
    label: control.label,
    value: control.value,
    disabled: control.disabled,
    persistenceKey: control.persistenceKey,
  };
  if (control.min != null) entry.min = control.min;
  if (control.max != null) entry.max = control.max;
  if (control.step != null) entry.step = control.step;
  if (control.disabledReason) entry.disabledReason = control.disabledReason;
  if (control.tooltip) entry.tooltip = control.tooltip;
  if (control.options) {
    entry.options = control.options.map((option) => ({
      id: option.id,
      label: option.label,
      ...(option.disabled ? { disabled: true } : {}),
    }));
  }
  return entry;
}

const clean = (value) => String(value ?? "").replace(/\s+/g, " ").trim();

// Filters to interactive input/select/textarea/radiogroup controls relevant to option panels
// (excludes noisy InfoTip "?" disclosure buttons while keeping tooltips/labels on inputs).
// Simple Studio SheetSelect buttons render `<button class="su-select">` inside `.su-field`
// beside an unlinked `<label>`, so resolve their field label from `.su-field > label` and
// retain their displayed selection value.
function optionControls(container, persistenceKey) {
  const nodes = [...container.querySelectorAll("input,textarea,select,button,[role=tab],[role=slider]")]
    .filter((node) => !node.closest("[hidden]"));
  return controls(container, persistenceKey)
    .map((control, index) => {
      const node = nodes[index];
      if (!node?.classList?.contains("su-select")) {
        return { control, isSheetSelect: false };
      }
      const field = node.closest(".su-field");
      const fieldLabelEl = field ? [...field.children].find((child) => child.tagName === "LABEL") : null;
      const fieldLabel = clean(fieldLabelEl?.textContent);
      const displayedValue = clean(node.querySelector("span")?.textContent ?? node.textContent);
      return {
        control: {
          ...control,
          label: fieldLabel || control.label,
          value: displayedValue || control.value,
        },
        isSheetSelect: true,
      };
    })
    .filter(({ control, isSheetSelect }) =>
      isSheetSelect ||
      control.role !== "button" ||
      control.label.startsWith("Model") ||
      control.label.startsWith("Resolution") ||
      control.label.startsWith("Voice") ||
      control.role === "radio",
    )
    .filter(({ control }) => !control.label.startsWith("About "))
    .map(({ control }) => summarizeControl(control));
}

export async function captureSurface(surface, catalog = currentCandidate()) {
  const mounted = await mount(catalog, surface, { advancedOpen: false });
  const { container, calls, persistenceKey, close } = mounted;
  try {
    // Check default disclosure state (disclosures must default collapsed; Image Studio's tab strip
    // defaults to the Model tab with Sampling/Finish closed and nested <details> collapsed).
    const defaultDisclosuresCollapsed = [...container.querySelectorAll("details")].every((el) => !el.open) &&
      (surface.studio !== "image" ||
        [...container.querySelectorAll('.image-settings-tabs [role="tab"]')]
          .filter((tab) => tab.getAttribute("data-tab") !== "model")
          .every((tab) => tab.getAttribute("aria-selected") === "false"));

    // Submit with untouched defaults
    const submit = submissionButton(container, surface.studio);
    calls.length = 0;
    if (submit && !submit.disabled) {
      await click(submit);
    }
    const defaultPayload = calls.length ? calls[0].payload : null;

    // Capture controls per tab (for Image Studio) or on the studio surface (for Simple Studios)
    const tabs = {};
    if (surface.studio === "image") {
      for (const tabLabel of surface.tabs) {
        await openSettingsTab(tabLabel, container);
        const panel = settingsPanel(container);
        tabs[tabLabel] = panel ? optionControls(panel, persistenceKey) : [];
      }
    } else {
      // Open SimpleImageStudio's Advanced fold if present to inventory its controls too
      const details = container.querySelector("details.su-advanced");
      if (details && !details.open) {
        const summary = details.querySelector("summary");
        if (summary) await click(summary);
      }
      tabs.main = optionControls(container, persistenceKey);
    }

    // Exercise representative scalar mutations and record emitted payload deltas
    const mutations = {};
    if (surface.studio === "image") {
      // Change Steps in Sampling tab (if visible and enabled)
      await openSettingsTab("Sampling", container);
      const panel = settingsPanel(container);
      const stepsInput = [...(panel?.querySelectorAll('input[type="number"]') ?? [])].find((node) =>
        node.closest("label")?.textContent?.trim().startsWith("Steps"),
      );
      if (stepsInput && !stepsInput.disabled) {
        const nextVal = String(Math.max(Number(stepsInput.min || 1), Math.min(Number(stepsInput.max || 50), 12)));
        calls.length = 0;
        await change(stepsInput, nextVal);
        if (submit && !submit.disabled) await click(submit);
        if (calls.length) mutations.steps = { set: nextVal, emittedSteps: calls[0].payload?.advanced?.steps ?? null };
      }
    } else if (surface.studio === "simpleImage") {
      // Change Variations chip if available
      const chips = container.querySelector('.su-chips[aria-label="Variations"]');
      const alt = chips?.querySelector('[aria-checked="false"]:not(:disabled)');
      if (alt) {
        calls.length = 0;
        await click(alt);
        if (submit && !submit.disabled) await click(submit);
        if (calls.length) mutations.variations = { set: alt.textContent.trim(), emittedCount: calls[0].payload?.count ?? null };
      }
    } else if (surface.studio === "simpleVideo" || surface.studio === "simpleAudio") {
      const chips = container.querySelector('.su-chips[aria-label="Duration"]');
      const alt = chips?.querySelector('[aria-checked="false"]:not(:disabled)');
      if (alt) {
        calls.length = 0;
        await click(alt);
        if (submit && !submit.disabled) await click(submit);
        if (calls.length) {
          mutations.duration = {
            set: alt.textContent.trim(),
            emittedDuration:
              calls[0].payload?.targetDurationSecs ??
              calls[0].payload?.durationSecs ??
              calls[0].payload?.duration ??
              null,
          };
        }
      }
    }

    return {
      id: surface.id,
      studio: surface.studio,
      platform: surface.platform,
      model: surface.model,
      mode: surface.mode,
      persistenceKey,
      defaultDisclosuresCollapsed,
      defaultPayload,
      tabs,
      mutations,
    };
  } finally {
    await close();
  }
}
