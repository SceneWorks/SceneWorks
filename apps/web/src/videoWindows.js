import { isMinimaxH3CatalogModel, MINIMAX_H3_FPS, MINIMAX_H3_GUIDE_LENGTHS, MINIMAX_H3_REFERENCE_MODEL } from "./minimaxH3Composition.js";

import {
  LTX23_AUDIO_RATE, LTX23_CONTINUITY_FPS, LTX23_CONTINUITY_MODEL, LTX23_MAX_FRAMES, ltx23GenerationMode, ltxCarryLengths,
} from "./ltxContinuity.js";

export const MAX_VIDEO_TIMELINE_FRAMES = 4_194_304;
export const VIDEO_WINDOW_AUDIO_RATE = 32_000;
export const VIDEO_WINDOW_LENGTHS = [...MINIMAX_H3_GUIDE_LENGTHS.filter((frames) => frames >= 124), 481];
const BLENDS = ["uniform", "linear", "cosine"];
const MAX_SEED = 18_446_744_073_709_551_615n;

const h3Windows = {
  audioRate: VIDEO_WINDOW_AUDIO_RATE,
  fps: [MINIMAX_H3_FPS],
  windowFrames: 192,
  overlapFrames: 39,
  windowLengths: VIDEO_WINDOW_LENGTHS,
  overlaps: MINIMAX_H3_GUIDE_LENGTHS.filter((frames) => frames >= 5),
  physical: (logical) => 5 + 17 * Math.ceil((Math.max(124, logical) - 5) / 17),
  handoff: (steps) => Math.floor(steps / 2),
  lateSteps: (steps, handoff) => steps - handoff,
};
const ltxWindows = {
  audioRate: LTX23_AUDIO_RATE,
  fps: LTX23_CONTINUITY_FPS,
  windowFrames: 361,
  overlapFrames: 25,
  windowLengths: ltxCarryLengths(LTX23_MAX_FRAMES).slice(1),
  overlaps: ltxCarryLengths(LTX23_MAX_FRAMES - 1),
  physical: (logical) => 1 + 8 * Math.ceil((logical - 1) / 8),
  steps: 8,
  handoff: () => 2,
  lateSteps: (steps, handoff) => steps - handoff + 3 - Math.min(handoff, 2),
};

export function videoWindowsProfile(model) {
  return model === LTX23_CONTINUITY_MODEL ? ltxWindows : h3Windows;
}

export function videoWindowsAvailable(model, mode) {
  if (model === LTX23_CONTINUITY_MODEL) return ltx23GenerationMode(mode);
  if (!isMinimaxH3CatalogModel(model)) return false;
  return model === MINIMAX_H3_REFERENCE_MODEL
    ? mode === "reference_to_video"
    : ["text_to_video", "image_to_video", "first_last_frame"].includes(mode);
}

export function newVideoWindows(model) {
  const profile = videoWindowsProfile(model);
  return {
    totalFrames: 720, windowFrames: profile.windowFrames, overlapFrames: profile.overlapFrames,
    blend: "linear", blendStrength: 1, ...(profile === h3Windows ? { preserveScene: true } : {}), windows: [],
  };
}

export function videoWindowSeedValid(value) {
  if (value == null || value === "") return true;
  if (typeof value === "number" && (!Number.isSafeInteger(value) || value < 0)) return false;
  const text = String(value).replace(/^0+(?=[0-9])/, "");
  return text.length <= 20 && /^[0-9]+$/.test(text) && BigInt(text) <= MAX_SEED;
}

export function formatVideoWindowDuration(frames, fps = MINIMAX_H3_FPS) {
  return `${(frames / fps).toFixed(3)} s`;
}

export function planVideoWindows(settings, { steps, fps = MINIMAX_H3_FPS, model, noAudio = false }) {
  const profile = videoWindowsProfile(model);
  const { totalFrames, windowFrames = profile.windowFrames, overlapFrames = profile.overlapFrames,
    handoffStep = profile.handoff(steps) } = settings;
  const stepsPerWindow = profile.steps ?? steps;
  const fail = (error) => ({ error });
  if (!profile.fps.includes(fps)) return fail(profile === h3Windows
    ? "Continuous MiniMax-H3 renders at 24 fps." : "Choose a supported LTX-2.3 frame rate.");
  if (!Number.isInteger(totalFrames) || totalFrames < 1 || totalFrames > MAX_VIDEO_TIMELINE_FRAMES) {
    return fail(`Choose a duration of 1 to ${MAX_VIDEO_TIMELINE_FRAMES.toLocaleString()} frames.`);
  }
  if (!profile.windowLengths.includes(windowFrames)) return fail("Choose a supported window length.");
  if (!profile.overlaps.includes(overlapFrames) || overlapFrames >= windowFrames) {
    return fail("Choose an overlap shorter than one window.");
  }
  const stride = windowFrames - overlapFrames;
  const count = 1 + Math.ceil(Math.max(0, totalFrames - windowFrames) / stride);
  const plan = {
    totalFrames, windowFrames, overlapFrames, stride, count, handoffStep, fps, model,
    audioRate: profile.audioRate,
    audioSampleCount: noAudio ? 0 : Math.round(totalFrames * profile.audioRate / fps),
  };
  if (!Number.isInteger(handoffStep) || handoffStep < 1 || handoffStep >= stepsPerWindow) {
    return { plan, error: "The handoff must leave at least one early step and one blended step. Increase the step count or change the handoff." };
  }
  const lateSteps = profile.lateSteps(stepsPerWindow, handoffStep);
  const error = (profile === ltxWindows && settings.preserveScene === false
    ? "LTX-2.3 continuous video keeps its opening scene through the handoff." : null) ??
    videoWindowsEditError(settings, count) ??
    (!BLENDS.includes(settings.blend ?? "linear") ||
      !Number.isFinite(settings.blendStrength ?? 1) ||
      (settings.blendStrength ?? 1) < 0 ||
      (settings.blendStrength ?? 1) > 1
      ? "Choose a blend curve and a strength from 0 to 1." : null);
  if (error) return { plan, error };
  if (settings.pauseAfterWindow != null && settings.pauseAfterBlendStep != null) {
    return { plan, error: "Choose one review point at a time." };
  }
  if (settings.pauseAfterWindow != null &&
      (!Number.isInteger(settings.pauseAfterWindow) || settings.pauseAfterWindow < 0 || settings.pauseAfterWindow >= count)) {
    return { plan, error: "Choose a review window within the timeline." };
  }
  if (settings.pauseAfterBlendStep != null &&
      (!Number.isInteger(settings.pauseAfterBlendStep) || settings.pauseAfterBlendStep < 1 || settings.pauseAfterBlendStep > lateSteps)) {
    return { plan, error: "Choose a pause within the blended steps." };
  }
  if (settings.previewOnPause && settings.pauseAfterWindow == null) {
    return { plan, error: "A preview needs an early window review." };
  }
  return { plan, error: null };
}

// Mirrors native output ownership without allocating a row per logical window.
export function videoWindowAt(plan, index) {
  const { totalFrames, windowFrames, overlapFrames, stride, count, model } = plan;
  if (!Number.isInteger(index) || index < 0 || index >= count) return null;
  const start = index * stride;
  const physicalFrames = videoWindowsProfile(model).physical(Math.min(windowFrames, totalFrames - start));
  const inset = Math.floor(overlapFrames / 2);
  return {
    start,
    physicalFrames,
    outputStart: index === 0 ? 0 : start + inset,
    outputEnd: index === count - 1 ? totalFrames : start + stride + inset,
  };
}

export function videoWindowsEditError(settings, count) {
  if (!videoWindowSeedValid(settings.seed)) return "Enter a master seed from 0 through 18446744073709551615.";
  const seen = new Set();
  for (const item of settings.windows ?? []) {
    if (!Number.isInteger(item.window) || item.window < 0 || item.window >= count || seen.has(item.window)) {
      return "A saved window override is outside the current timeline. Remove it or restore the previous window settings.";
    }
    seen.add(item.window);
    if (!videoWindowSeedValid(item.seed)) return `Window ${item.window + 1} needs an unsigned 64-bit seed.`;
    if (item.prompt != null && (typeof item.prompt !== "string" || !item.prompt.trim())) {
      return `Window ${item.window + 1} needs a nonempty prompt or no prompt override.`;
    }
  }
  return null;
}

export function editVideoWindow(settings, index, edit) {
  const windows = (settings.windows ?? []).filter(({ window }) => window !== index);
  const old = settings.windows?.find(({ window }) => window === index);
  const { prompt, seed } = { ...old, ...edit };
  if (prompt?.trim() || (seed != null && seed !== "")) {
    windows.push({
      window: index,
      ...(prompt?.trim() ? { prompt } : {}),
      ...(seed != null && seed !== "" ? { seed: String(seed) } : {}),
    });
  }
  return { ...settings, windows: windows.sort((a, b) => a.window - b.window) };
}

export function replayVideoWindowSeeds(settings, keepSeed) {
  if (keepSeed) return settings;
  const [high, low] = crypto.getRandomValues(new Uint32Array(2));
  const seed = ((BigInt(high) << 32n) | BigInt(low)).toString();
  const windows = (settings.windows ?? []).flatMap(({ window, prompt }) => (
    prompt?.trim() ? [{ window, prompt }] : []
  ));
  return { ...settings, seed, windows };
}

export function authoredVideoWindows(settings) {
  const { seed, ...options } = settings;
  return seed == null || seed === "" ? options : { ...options, seed };
}

export function videoWindowsRunSettings(settings, pause) {
  const { pauseAfterWindow: _early, pauseAfterBlendStep: _late, previewOnPause: _preview, ...options } = authoredVideoWindows(settings);
  if (pause?.window != null) {
    return { ...options, pauseAfterWindow: pause.window, previewOnPause: true };
  }
  if (pause?.blend != null) return { ...options, pauseAfterBlendStep: pause.blend };
  return options;
}
