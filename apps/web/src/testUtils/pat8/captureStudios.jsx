// PAT-8 control-inventory and behavioral observation helper for Video, Audio, YuE2 Song Lab,
// Training, and Document studios. Built directly on `testUtils/catalogBaseline/harness.jsx`
// without modifying `capture.jsx` or `imageAndSimpleBaseline.json`.
import { currentCandidate } from "../catalogBaseline/candidate.js";
import { change, click, controls, mount, submissionButton } from "../catalogBaseline/harness.jsx";

export const PAT8_STUDIOS_BASE_COMMIT = "45e1691a1f42f21f757e4a9f42085cdeb0c48d41";

export const VIDEO_AUDIO_TRAINING_SURFACES = [
  // Video Studio: Wan Lightning, MiniMax H3 (Turbo + Veda), LTX-2.3, LTX-2.5, SVD, extend_clip, macOS tier
  {
    id: "video:wan_2_2_t2v_14b:linux:t2v",
    platform: "linux",
    studio: "video",
    model: "wan_2_2_t2v_14b",
    mode: "text_to_video",
    tabs: ["Model & output", "Character & LoRAs", "Style & look", "Sampling"],
  },
  {
    id: "video:minimax_h3:linux:t2v",
    platform: "linux",
    studio: "video",
    model: "minimax_h3",
    mode: "text_to_video",
    tabs: ["Model & output", "Sampling"],
  },
  {
    id: "video:ltx_2_3:linux:t2v",
    platform: "linux",
    studio: "video",
    model: "ltx_2_3",
    mode: "text_to_video",
    tabs: ["Model & output", "Sampling"],
  },
  {
    id: "video:ltx_2_5:linux:t2v",
    platform: "linux",
    studio: "video",
    model: "ltx_2_5",
    mode: "text_to_video",
    tabs: ["Model & output", "Sampling"],
  },
  {
    id: "video:svd:linux:i2v",
    platform: "linux",
    studio: "video",
    model: "svd",
    mode: "image_to_video",
    tabs: ["Model & output", "Sampling"],
  },
  {
    id: "video:wan_2_2:linux:extend",
    platform: "linux",
    studio: "video",
    model: "wan_2_2",
    mode: "extend_clip",
    tabs: ["Model & output", "Sampling"],
  },
  {
    id: "video:ltx_2_3:macos:t2v",
    platform: "macos",
    studio: "video",
    model: "ltx_2_3",
    mode: "text_to_video",
    tabs: ["Model & output", "Sampling"],
  },
  // Audio Studio & YuE2 Song Lab
  {
    id: "audio:kokoro_82m:linux:speech",
    platform: "linux",
    studio: "audio",
    model: "kokoro_82m",
    mode: "speech",
  },
  {
    id: "audio:acestep_v15_turbo:linux:music",
    platform: "linux",
    studio: "audio",
    model: "acestep_v15_turbo",
    mode: "music",
  },
  {
    id: "audio:moss_sfx_v2:linux:sfx",
    platform: "linux",
    studio: "audio",
    model: "moss_sfx_v2",
    mode: "sfx",
  },
  {
    id: "audio:openvoice_v2:linux:voiceclone",
    platform: "linux",
    studio: "audio",
    model: "openvoice_v2",
    mode: "voiceclone",
  },
  {
    id: "audio:yue_en_icl:linux:music",
    platform: "linux",
    studio: "audio",
    model: "yue_en_icl",
    mode: "music",
  },
  {
    id: "audio:yue2:linux:song_lab",
    platform: "linux",
    studio: "audio",
    model: "yue2",
    mode: "song_lab",
  },
  // Training Studio (standard LoRA, video MoE LoRA, Iris generation, Iris depth, Iris restoration)
  {
    id: "training:z_image_turbo_lora:linux",
    platform: "linux",
    studio: "training",
    model: "z_image_turbo_lora",
    mode: "train",
  },
  {
    id: "training:wan_t2v_14b_lora:linux",
    platform: "linux",
    studio: "training",
    model: "wan_t2v_14b_lora",
    mode: "train",
  },
  {
    id: "training:iris_3b_generation:linux",
    platform: "linux",
    studio: "training",
    model: "iris_3b_generation",
    mode: "train",
  },
  {
    id: "training:iris_3b_depth:linux",
    platform: "linux",
    studio: "training",
    model: "iris_3b_depth",
    mode: "train",
  },
  {
    id: "training:iris_3b_restore:linux",
    platform: "linux",
    studio: "training",
    model: "iris_3b_restore",
    mode: "train",
  },
  // Document Studio (SenseNova interleave)
  {
    id: "document:sensenova_u1_8b:linux:interleave",
    platform: "linux",
    studio: "document",
    model: "sensenova_u1_8b",
    mode: "interleave",
  },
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

function optionControls(container, persistenceKey) {
  return controls(container, persistenceKey)
    .filter((control) => control.role !== "button" && control.role !== "tab")
    .filter((control) => !control.label.startsWith("About "))
    .map(summarizeControl);
}

async function openVideoSettingsTab(tabLabel, container) {
  const tab = [...container.querySelectorAll('.studio-settings-tabs [role="tab"]')].find((node) =>
    node.textContent.trim().startsWith(tabLabel),
  );
  if (!tab) return null;
  if (tab.getAttribute("aria-selected") !== "true") {
    await click(tab);
  }
  return container.querySelector('.studio-settings-tabs [role="tabpanel"]:not([hidden])');
}

function checkDefaultDisclosuresCollapsed(surface, container) {
  const nativeDetailsClosed = [...container.querySelectorAll("details")].every((el) => !el.open);
  const advancedTogglesClosed = [...container.querySelectorAll(".advanced-section-toggle")].every(
    (el) => el.getAttribute("aria-expanded") !== "true",
  );
  if (surface.studio === "video") {
    const nonModelClosed = [...container.querySelectorAll('.studio-settings-tabs [role="tab"]')]
      .filter((tab) => tab.getAttribute("data-tab") !== "model")
      .every((tab) => tab.getAttribute("aria-selected") === "false");
    return nativeDetailsClosed && advancedTogglesClosed && nonModelClosed;
  }
  return nativeDetailsClosed && advancedTogglesClosed;
}

export async function captureStudioSurface(surface, catalog = currentCandidate(), overrides = {}) {
  const saved = { advancedOpen: false };
  if (surface.studio === "audio" && surface.mode === "song_lab") {
    saved.songLab = true;
  }
  const mounted = await mount(catalog, surface, saved, overrides);
  const { container, calls, persistenceKey, close } = mounted;
  try {
    const scope =
      surface.studio === "training"
        ? container.querySelector(".training-config-panel") ?? container
        : container;

    if (surface.studio === "audio" && surface.mode === "song_lab") {
      const gate = scope.querySelector('[data-testid="yue2-gate"]');
      if (gate) {
        for (const box of [...gate.querySelectorAll('input[type="checkbox"]')]) {
          if (!box.checked) await click(box);
        }
        const enableBtn = gate.querySelector("button.prompt-cta");
        if (enableBtn && !enableBtn.disabled) await click(enableBtn);
      }
    }

    const defaultDisclosuresCollapsed = checkDefaultDisclosuresCollapsed(surface, scope);

    if (surface.studio === "document") {
      const promptArea = scope.querySelector("textarea");
      if (promptArea) await change(promptArea, "A lighthouse in heavy fog");
    }
    if (surface.studio === "training") {
      const datasetSelect = [...scope.querySelectorAll("label")]
        .find((node) => node.textContent.trim().startsWith("Dataset"))
        ?.querySelector("select");
      if (datasetSelect) await change(datasetSelect, "baseline-dataset");
    }

    const submit = submissionButton(scope, surface.studio);
    calls.length = 0;
    if (submit && !submit.disabled) {
      await click(submit);
    }
    const defaultPayload = calls.length ? calls[0].payload : null;

    const sections = {};
    if (surface.studio === "video") {
      for (const tabLabel of surface.tabs ?? ["Model & output", "Sampling"]) {
        const panel = await openVideoSettingsTab(tabLabel, scope);
        sections[tabLabel] = panel ? optionControls(panel, persistenceKey) : [];
      }
    } else if (surface.studio === "audio" && surface.mode === "song_lab") {
      const lab = scope.querySelector('[data-testid="yue2-song-lab"]') ?? scope;
      for (const toggle of [...lab.querySelectorAll(".advanced-section-toggle")]) {
        if (toggle.getAttribute("aria-expanded") !== "true") await click(toggle);
      }
      for (const details of [...lab.querySelectorAll("details")]) {
        if (!details.open) {
          const summary = details.querySelector("summary");
          if (summary) await click(summary);
        }
      }
      sections.main = optionControls(lab, persistenceKey);
    } else {
      for (const toggle of [...scope.querySelectorAll(".advanced-section-toggle")]) {
        if (toggle.getAttribute("aria-expanded") !== "true") await click(toggle);
      }
      for (const details of [...scope.querySelectorAll("details")]) {
        if (!details.open) {
          const summary = details.querySelector("summary");
          if (summary) await click(summary);
        }
      }
      sections.main = optionControls(scope, persistenceKey);
    }

    const mutations = {};
    if (surface.studio === "video") {
      const samplingPanel = await openVideoSettingsTab("Sampling", scope);
      const seedInput = [...(samplingPanel?.querySelectorAll('input[type="number"]') ?? [])].find((node) =>
        node.closest("label")?.textContent?.trim().startsWith("Seed"),
      );
      if (seedInput && !seedInput.disabled) {
        calls.length = 0;
        await change(seedInput, "777");
        if (submit && !submit.disabled) await click(submit);
        if (calls.length) mutations.seed = { set: "777", emittedSeed: calls[0].payload?.seed ?? null };
      }
    } else if (surface.studio === "audio" && surface.mode !== "song_lab") {
      const seedInput = [...scope.querySelectorAll('input[type="number"]')].find((node) =>
        node.closest("label")?.textContent?.trim().startsWith("Seed"),
      );
      if (seedInput && !seedInput.disabled) {
        calls.length = 0;
        await change(seedInput, "777");
        if (submit && !submit.disabled) await click(submit);
        if (calls.length) mutations.seed = { set: "777", emittedSeed: calls[0].payload?.seed ?? null };
      }
    } else if (surface.studio === "document") {
      const maxImagesInput = [...scope.querySelectorAll('input[type="number"]')].find((node) =>
        node.closest("label")?.textContent?.trim().startsWith("Max images"),
      );
      if (maxImagesInput && !maxImagesInput.disabled) {
        calls.length = 0;
        await change(maxImagesInput, "4");
        if (submit && !submit.disabled) await click(submit);
        if (calls.length) mutations.maxImages = { set: "4", emittedMaxImages: calls[0].payload?.maxImages ?? null };
      }
    } else if (surface.studio === "training") {
      const stepsInput = [...scope.querySelectorAll('input[type="number"]')].find((node) =>
        node.closest("label")?.textContent?.trim().startsWith("Steps"),
      );
      if (stepsInput && !stepsInput.disabled) {
        calls.length = 0;
        await change(stepsInput, "150");
        if (submit && !submit.disabled) await click(submit);
        if (calls.length) mutations.steps = { set: "150", emittedSteps: calls[0].payload?.config?.steps ?? null };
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
      sections,
      mutations,
    };
  } finally {
    await close();
  }
}
