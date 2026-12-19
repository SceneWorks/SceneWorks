// Video-model `limits` readers the generation FORM needs, not only the enqueue gate (sc-17161).
//
// Three declared facts had no web reader at all before this story, and each one let the studio
// build a request the server then refused:
//
//   * the four sc-17160 reference caps (`maxReferenceAssets` / `maxSourceClipAssets` /
//     `maxReferenceAudioAssets` / `maxCombinedReferenceAssets`). MiniMax-H3 Ref2VA is the first
//     model whose per-list caps do NOT multiply out to its real ceiling — 9 + 3 + 3 is 15 files
//     against a 12-file limit — so the combined cap is the only one that can refuse a selection in
//     which every individual picker is inside its own cap.
//   * `limits.hardMinSteps` (sc-19426). The Steps input hardcoded `min="1"`, so a 1-step
//     MiniMax-H3 request submitted cleanly and came back as a 400 from `steps_limit_error`.
//
// The DEFAULTS here are the same blanket values `reference_caps` applies in
// `crates/sceneworks-core/src/video_request.rs` — images/clips 8, audio 0 — so a model that
// declares nothing behaves exactly as it did before this module existed. Audio defaulting to
// ZERO is the load-bearing one: audio references are surface no shipped engine consumed before
// MiniMax-H3, so a model has to declare that it takes them before the picker appears.

import { parseResolution } from "./resolutionMatch.js";
import { editableRefModOptions, isArtifactSha256, normalizeRefModOptions } from "./refModComposition.js";

// `limits.maxReferenceAssets` when the model declares none — `DEFAULT_MAX_REFERENCE_ASSETS`.
export const DEFAULT_MAX_REFERENCE_ASSETS = 8;
// `limits.maxSourceClipAssets` when the model declares none.
export const DEFAULT_MAX_SOURCE_CLIP_ASSETS = 8;
// `limits.maxReferenceAudioAssets` when the model declares none. Zero, deliberately — see above.
export const DEFAULT_MAX_REFERENCE_AUDIO_ASSETS = 0;

// A cap is DECLARED only when it is a non-negative integer. Anything else (a string, a float, a
// negative) is not a constraint anyone could satisfy, so it falls back to the blanket rather than
// bricking the model — the same never-block-without-evidence posture `reference_caps` takes.
function declaredCap(limits, key) {
  const value = limits?.[key];
  return Number.isInteger(value) && value >= 0 ? value : null;
}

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
    refMods: declaredCap(limits, "maxRefMods") ?? DEFAULT_MAX_REF_MODS,
  };
}

// `limits.maxRefMods` when the model declares none. Zero, deliberately (SW-6056).
export const DEFAULT_MAX_REF_MODS = 0;
// Strength a freshly selected RefMod starts at.
export const DEFAULT_REF_MOD_STRENGTH = 1;

/**
 * Canonical `refModIds` selections ([{ id, strength, options?, artifactSha256?, name? }]) from saved/replayed state: drops entries
 * without an id, de-duplicates by id (first wins), clamps strength into 0..1 (default 1 when absent
 * or not a number). It never cuts the list to the model's `limits.maxRefMods`: both studios refuse a
 * longer one and say how many to remove, so the user chooses which.
 */
export function normalizeRefModSelections(value, { editing = false } = {}) {
  if (!Array.isArray(value)) return [];
  const seen = new Set();
  const out = [];
  for (const entry of value) {
    const id = typeof entry?.id === "string" ? entry.id.trim() : "";
    if (!id || seen.has(id)) continue;
    seen.add(id);
    // Only a real number is a strength: `null`, `""` and booleans would coerce to 0 and silently
    // disable a RefMod the record meant at full strength.
    const raw = typeof entry.strength === "number" ? entry.strength : Number.NaN;
    const strength = Number.isFinite(raw) ? Math.min(1, Math.max(0, raw)) : DEFAULT_REF_MOD_STRENGTH;
    const selection = { id, strength };
    // SW-6059: the per-RefMod composition options and the artifact the request was pinned to
    // survive drafts, presets and replay (canonical form: an identity row stays bare).
    // `editing` keeps the composition panel's axis-membership index (SW-6062), so undoing a
    // preset puts an in-progress edit back unchanged; the wire form drops it.
    const options = editing ? editableRefModOptions(entry.options) : normalizeRefModOptions(entry.options);
    if (options) selection.options = options;
    if (isArtifactSha256(entry.artifactSha256)) selection.artifactSha256 = entry.artifactSha256;
    // SW-7369: the name the API recorded, which is all that names a RefMod deleted since.
    if (typeof entry.name === "string" && entry.name.trim()) selection.name = entry.name;
    out.push(selection);
  }
  return out;
}

/** `limits.maxRefMods` for a model entry (0 when undeclared). */
export function maxRefModsForModel(model) {
  return referenceCaps(model).refMods;
}

/**
 * The Steps floor a model declares (`limits.hardMinSteps`, sc-19426), or 1 when it declares none.
 *
 * The unit is MODEL EVALUATIONS (NFE): MiniMax-H3's engine builds `linspace(1, 0, steps + 1)`,
 * appending the terminal 0 itself, so `steps: 1` is a legal 2-point grid that renders — as noise,
 * a single Euler jump from pure randomness. The declared floor of 2 is therefore a PRODUCT
 * judgement (the corrected sc-18726 account in the manifest's `hardMinSteps` comment; the earlier
 * "steps drive steps-1 evaluations, so 1 is unrenderable" reading described diffusers'
 * `num_inference_steps`, not this key). Either way it is REFUSED rather than quietly raised, and
 * the form has to know the floor before it lets the value be typed.
 */
export function minStepsForModel(model) {
  const declared = model?.limits?.hardMinSteps;
  return Number.isInteger(declared) && declared > 0 ? declared : 1;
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
