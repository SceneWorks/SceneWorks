// Video-model `limits` readers the generation FORM needs, not only the enqueue gate (sc-17161).
//
// The four sc-17160 reference caps (`maxReferenceAssets` / `maxSourceClipAssets` /
// `maxReferenceAudioAssets` / `maxCombinedReferenceAssets`) let the form enforce MiniMax-H3
// Ref2VA's combined ceiling even when each reference picker stays within its own cap.
//
// The DEFAULTS here are the same blanket values `reference_caps` applies in
// `crates/sceneworks-core/src/video_request.rs` — images/clips 8, audio 0 — so a model that
// declares nothing behaves exactly as it did before this module existed. Audio defaulting to
// ZERO is the load-bearing one: audio references are surface no shipped engine consumed before
// MiniMax-H3, so a model has to declare that it takes them before the picker appears.

import { parseResolution } from "./resolutionMatch.js";
import { declaredCap, maxRefModsForModel } from "./modelLimits.js";

// `limits.maxReferenceAssets` when the model declares none — `DEFAULT_MAX_REFERENCE_ASSETS`.
export const DEFAULT_MAX_REFERENCE_ASSETS = 8;
// `limits.maxSourceClipAssets` when the model declares none.
export const DEFAULT_MAX_SOURCE_CLIP_ASSETS = 8;
// `limits.maxReferenceAudioAssets` when the model declares none. Zero, deliberately — see above.
export const DEFAULT_MAX_REFERENCE_AUDIO_ASSETS = 0;

/** Keep the video size menu within the model's declared minimum per edge. */
export function videoResolutionOptions(model, fallback = []) {
  const options = model?.limits?.resolutions ?? fallback;
  const min = declaredCap(model?.limits, "minDimension");
  if (!min) return options;
  return options.filter((option) => {
    const dimensions = parseResolution(option);
    return dimensions && dimensions.width >= min && dimensions.height >= min;
  });
}

/**
 * The per-model reference-media caps, plus whether the model DECLARED a source-clip cap.
 *
 * `clipsDeclared` is not the same question as `clips > 0`: every model resolves to a non-zero
 * clip cap through the blanket default, so `clips > 0` would offer a reference-clip picker on a
 * reference→video engine that encodes reference IMAGES only and would silently ignore the
 * clips. Only a model that says it takes reference clips gets the picker.
 */
export function referenceCaps(model) {
  const limits = model?.limits;
  const clips = declaredCap(limits, "maxSourceClipAssets");
  return {
    images: declaredCap(limits, "maxReferenceAssets") ?? DEFAULT_MAX_REFERENCE_ASSETS,
    clips: clips ?? DEFAULT_MAX_SOURCE_CLIP_ASSETS,
    audio: declaredCap(limits, "maxReferenceAudioAssets") ?? DEFAULT_MAX_REFERENCE_AUDIO_ASSETS,
    combined: declaredCap(limits, "maxCombinedReferenceAssets"),
    clipsDeclared: clips !== null,
    // SW-6056: saved RefMods (`limits.maxRefMods`). Zero when undeclared — like audio, only a model
    // that says it consumes RefMods (MiniMax-H3 References) gets the picker. RefMods are latents,
    // not files, so they do not count toward `combined`.
    refMods: maxRefModsForModel(model),
  };
}

/**
 * A duration menu entry as seconds, trimmed to 2 dp with trailing zeros dropped.
 *
 * MiniMax-H3 is the first video model whose durations are not integers — its fourteen `17n + 5`
 * lattice rungs are frame counts divided by 24 — and the raw values render as "5.1667s",
 * "6.5833s", "10.8333s". The stored value is untouched; only the label is rounded, because the
 * enqueue gate matches the exact `limits.durations` number.
 */
export function formatDurationSeconds(seconds) {
  const value = Number(seconds);
  if (!Number.isFinite(value)) return "";
  return String(Number(value.toFixed(2)));
}

/**
 * A duration menu entry with the frame count it resolves to, e.g. `5.17s · 124 frames`.
 *
 * The frame count is what the menu is really enumerating: MiniMax-H3's legal clip lengths are a
 * FRAME lattice (`17n + 5`), and "5.17s" on its own reads like a rounded slider position rather
 * than one of exactly fourteen renderable values. `Math.round` is exact here by construction —
 * each rung is `frames / fps` — and any model with an integral duration is unchanged in meaning.
 */
export function formatDurationOption(seconds, fps) {
  const label = `${formatDurationSeconds(seconds)}s`;
  const rate = Number(fps);
  if (!Number.isFinite(rate) || rate <= 0) return label;
  const frames = Math.round(Number(seconds) * rate);
  return Number.isFinite(frames) && frames > 0 ? `${label} · ${frames} frames` : label;
}
