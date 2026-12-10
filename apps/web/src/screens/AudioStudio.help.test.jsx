// SW-7501 — the top-bar help icon follows the Audio Studio sub-view: the standard mode tab, the
// Song Lab, its licence screen and its tabs. Reads the target the shell would open from the real
// docs/help corpus.
import React, { act } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { click, mountRoot, settle, unmountRoot } from "../testUtils/dom.js";
import { waitForLazyScreenImports } from "../components/LazyScreen.jsx";
import { HelpActionsContext } from "../help/helpActions.js";
import { helpIconTarget, testHelpActions } from "../testUtils/helpTarget.js";

let helpActions;
const HelpShell = ({ children }) => <HelpActionsContext.Provider value={helpActions}>{children}</HelpActionsContext.Provider>;

vi.mock("../hooks/usePortableFeedback.js", () => ({ usePortableFeedback: () => ({ state: "valid" }) }));
const { ack } = vi.hoisted(() => ({ ack: { value: false, pending: false } }));
vi.mock("../api.js", async (importOriginal) => ({
  ...(await importOriginal()),
  apiFetch: vi.fn(async (path, _token, options = {}) => {
    if (path === "/api/v1/models/yue2/license-acknowledgment") {
      if (ack.pending) return new Promise(() => {});
      if (options.method === "PUT") ack.value = true;
      return { modelId: "yue2", required: true, termsSha256: "t", acknowledged: ack.value };
    }
    if (path.endsWith("/score-versions") || path.endsWith("/comparisons")) return { items: [], unreadable: [] };
    return {};
  }),
}));
vi.mock("../uiPreferences.js", async (importOriginal) => ({
  ...(await importOriginal()),
  persistNavigationPreferences: vi.fn(() => Promise.resolve()),
}));

import { AppContext } from "../context/AppContext.js";
import { AudioStudio } from "./AudioStudio.jsx";
import { seedStudioSettingsFromServer } from "../hooks/useStudioSettings.js";

const KOKORO = {
  id: "kokoro_82m",
  name: "Kokoro 82M (Speech)",
  type: "audio",
  audio: { voices: [{ id: "af_heart", label: "Heart" }], languages: ["en-US"], sampleRates: [24000], maxDurationSecs: 30 },
};
const MOSS = { id: "moss_sfx_v2", name: "MOSS SoundEffect v2 (SFX)", type: "audio", audio: { sampleRates: [48000], maxDurationSecs: 30 } };
const ACESTEP = {
  id: "acestep_v15_turbo",
  name: "ACE-Step v1.5 XL Turbo (Music)",
  type: "audio",
  audio: { sampleRates: [48000], maxDurationSecs: 600, editModes: ["repaint"], conditioning: ["AudioEdit"] },
};
const OPENVOICE = { id: "openvoice_v2", name: "OpenVoice V2", type: "audio", audio: { sampleRates: [22050], conditioning: ["ReferenceAudio"] } };
const YUE2 = {
  id: "yue2",
  name: "YuE2 Song Generation (Experimental, Noncommercial)",
  type: "audio",
  experimental: true,
  nonCommercial: true,
  requiresLicenseAcknowledgment: true,
  licenseNotice: "Noncommercial use only.",
  audio: { sampleRates: [48000], supportsGuidance: true, supportsSymbolicSong: true, supportsAudioArtifacts: true },
  installState: "installed",
  installedChoices: { decoder: ["standard"] },
  hasVariantMatrix: true,
  variants: [{ variant: "bf16", installState: "installed" }],
};

function context(models) {
  return {
    token: "tok",
    activeProject: { id: "project_1", name: "My Project" },
    assets: [],
    models,
    audioModels: models,
    jobs: [],
    audioLocalJobs: [],
    recentAudioAssets: [],
    jobAction: vi.fn(),
    createAudioJob: vi.fn(async () => null),
    createModelDownloadJob: vi.fn(),
    rememberLocalGenerationJob: vi.fn(),
    setActiveView: vi.fn(),
    requestedGpu: "auto",
    preferencesHydrated: true,
  };
}

const buttonWithText = (root, text) =>
  [...root.querySelectorAll("button")].find((button) => button.textContent.replace(/\s+/g, " ").trim() === text);
const target = () => helpIconTarget(helpActions, "advanced", "Audio");

describe("Audio Studio help sub-views (SW-7501)", () => {
  let container;
  let root;
  beforeEach(() => {
    globalThis.IS_REACT_ACT_ENVIRONMENT = true;
    helpActions = testHelpActions();
    window.localStorage.clear();
    ack.value = false;
    ack.pending = false;
    ({ container, root } = mountRoot());
  });
  afterEach(async () => {
    await unmountRoot(root, container);
  });

  async function render(models) {
    await act(async () => {
      root.render(
        <HelpShell>
          <AppContext.Provider value={context(models)}>
            <AudioStudio />
          </AppContext.Provider>
        </HelpShell>,
      );
    });
    await settle({ microtasks: 10 });
  }

  it("opens the section for the active mode tab", async () => {
    await render([KOKORO, MOSS, ACESTEP, OPENVOICE]);
    expect(target()).toEqual({ topic: "audio-studio", anchor: "speech" });
    for (const [label, anchor] of [["Music", "music"], ["Sound FX", "sound-fx"], ["Voice Clone", "voice-clone"], ["Speech", "speech"]]) {
      await click(buttonWithText(container.querySelector(".mode-control"), label));
      expect(target(), label).toEqual({ topic: "audio-studio", anchor });
    }
  });

  // SW-7505: the Prompt guide dialog's own help button resolves to its section.
  it("opens the Prompt guide section while the Prompt guide dialog is open", async () => {
    await render([KOKORO, MOSS, ACESTEP, OPENVOICE]);
    await click(buttonWithText(container, "Prompt guide"));
    expect(target()).toEqual({ topic: "audio-studio", anchor: "prompt-guide" });
    await act(async () => waitForLazyScreenImports());
    const close = [...document.body.querySelectorAll('[role="dialog"] button')].find((node) => node.textContent.trim() === "Close");
    await click(close);
    expect(target()).toEqual({ topic: "audio-studio", anchor: "speech" });
  });

  it("opens the page topic while the model gate covers the page", async () => {
    await render([]);
    expect(container.textContent).toContain("Audio Studio needs an audio model");
    expect(target()).toEqual({ topic: "audio-studio", anchor: null });
  });

  it("opens the Song Lab section for a saved Song Lab while the licence check is pending", async () => {
    ack.pending = true;
    seedStudioSettingsFromServer({ project_1: { audio: { songLab: true } } });
    await render([KOKORO, YUE2]);
    expect(container.textContent).toContain("Checking your licence acceptance");
    expect(container.querySelector('[data-testid="yue2-gate"]')).toBeNull();
    expect(target()).toEqual({ topic: "audio-studio", anchor: "song-lab" });
  });

  it("follows the Song Lab from its licence screen to its tabs, and back to the mode", async () => {
    await render([KOKORO, YUE2]);
    await click(container.querySelector('[data-testid="yue2-lab-tab"]'));
    await settle({ microtasks: 10 });
    expect(container.querySelector('[data-testid="yue2-gate"]')).toBeTruthy();
    expect(target()).toEqual({ topic: "audio-studio", anchor: "enable-the-song-lab" });

    const gate = () => container.querySelector('[data-testid="yue2-gate"]');
    for (const index of [0, 1]) await click(gate().querySelectorAll('input[type="checkbox"]')[index]);
    await click(buttonWithText(gate(), "Enable the experimental Song Lab"));
    await settle({ microtasks: 10 });
    expect(target()).toEqual({ topic: "audio-studio", anchor: "compose" });

    const lab = container.querySelector('[data-testid="yue2-song-lab"]');
    for (const [label, anchor] of [["Cover", "cover"], ["Scores", "scores"], ["Compare", "compare"], ["Compose", "compose"]]) {
      await click([...lab.querySelectorAll('[role="tab"]')].find((tab) => tab.textContent.trim() === label));
      await settle({ microtasks: 10 });
      expect(target(), label).toEqual({ topic: "audio-studio", anchor });
    }

    await click(buttonWithText(container.querySelector(".mode-control"), "Speech"));
    expect(target()).toEqual({ topic: "audio-studio", anchor: "speech" });
  });
});
