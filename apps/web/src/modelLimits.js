// Model limits and RefMod selections shared by image and video generation forms.
import { editableRefModOptions, isArtifactSha256, normalizeRefModOptions } from "./refModComposition.js";

// A cap is DECLARED only when it is a non-negative integer. Anything else (a string, a float, a
// negative) is not a constraint anyone could satisfy, so it falls back to the blanket rather than
// bricking the model — the same never-block-without-evidence posture `reference_caps` takes.
export function declaredCap(limits, key) {
  const value = limits?.[key];
  return Number.isInteger(value) && value >= 0 ? value : null;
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
  return declaredCap(model?.limits, "maxRefMods") ?? DEFAULT_MAX_REF_MODS;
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
