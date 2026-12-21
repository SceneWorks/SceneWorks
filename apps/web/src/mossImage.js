export { isMossImage, isMossEdit } from "./mossImageIdentity.js";
import { mossAdvancedWire } from "./mossImageAdvanced.js";
// Product wire spelling follows gen-core::moss_image::MossImageOptions.
// What every request falls back to. A restored recipe, preset or draft without the skip window keeps
// that omission, which follows the SLG window or the whole schedule, as it did when it was saved.
export const mossBaseDefaults = () => ({ acceleration: "off", max_sequence_length: 4096 });
// Fresh Studio state: layer 22 leaves the unconditional pass for the first half of the schedule, as
// ComfyUI's MOSS template (SkipLayerGuidanceDiTSimple 0-0.5) and the Serenity recipe run it.
export const MOSS_UNCOND_SKIP_WINDOW = { uncond_skip_start: 0, uncond_skip_stop: 0.5 };
export const mossDefaults = () => ({ ...mossBaseDefaults(), ...MOSS_UNCOND_SKIP_WINDOW });
export const mossEditDefaults = () => ({ reference_max_edge: 512, use_kv_cache: true });
export const mossEditGenerationDefaults = () => ({ width: 512, height: 512, steps: 30, guidanceScale: 4, schedulerShift: 5 });


export const mossLegacyDmd = (options) => ["unmerged_bf16", "full_fp32"].includes(options?.acceleration);
export const mossEightStepFlow = (options) => ["turbo8_bf16", "turbo8_fp32"].includes(options?.acceleration);
export const mossFourStep = (options) => ["turbo4_bf16", "turbo4_fp32"].includes(options?.acceleration);
// data-archetype's DMD2 LoRA: eight steps from its own sampler and schedule, which stay changeable.
export const mossDmd2 = (options) => options?.acceleration === "dmd2_bf16";
export const mossFlowSampling = (options) => mossFourStep(options) || mossEightStepFlow(options) || mossDmd2(options);
export const mossEightStep = (options) => mossLegacyDmd(options) || mossEightStepFlow(options);
export function mossEightStepAcceleration(options, flow) {
  const full = ["full_fp32", "turbo8_fp32"].includes(options?.acceleration);
  return flow ? full ? "turbo8_fp32" : "turbo8_bf16" : full ? "full_fp32" : "unmerged_bf16";
}
export const mossAccelerated = (options) => Boolean(options?.acceleration && options.acceleration !== "off");
export function mossWireOptions(options) {
  const value = { ...mossBaseDefaults(), ...options };
  // Shared Studio PAG controls govern outgoing PAG via top-level `advanced.pag`.
  delete value.pag;
  // DMD's fixed step codes have no flow schedule, unconditional branch or SLG. The 4-step, 8-step and
  // DMD2 LoRAs sample the ordinary flow schedule, so the user's controls ride along with them.
  if (mossLegacyDmd(value)) {
    delete value.training_shift;
    delete value.uncond_skip_layers;
    delete value.uncond_skip_start;
    delete value.uncond_skip_stop;
    delete value.slg;
  }
  return value;
}
// Hydrate inactive ordinary controls through the same state setters/snapshots as
// active controls, so selecting None restores the author's previous settings.
export function mossPresetWithOrdinarySettings(preset) {
  const defaults = preset?.defaults;
  if (!defaults) return preset;
  const active = defaults.mossImage ?? {};
  const flow = mossFlowSampling(active);
  // An accelerated preset's top-level steps, Guidance and Schedule shift are the values its render
  // used and the ones Preset Manager edits, so they are the one source for the accelerated controls.
  const accelerated = mossAccelerated(active) ? {
    ...(defaults.steps != null ? { mossDmdSteps: defaults.steps } : {}),
    ...(flow ? { mossAccelGuidance: defaults.guidanceScale ?? "", mossAccelShift: defaults.schedulerShift ?? null } : {}),
  } : {};
  const ordinary = defaults.mossOrdinarySettings;
  if (!ordinary) return Object.keys(accelerated).length ? { ...preset, defaults: { ...defaults, ...accelerated } } : preset;
  // `sampling` is restored on switching Off; the preset's own sampler stays the active one.
  const { options, sampling, ...controls } = ordinary;
  return { ...preset, defaults: { ...defaults, ...controls, ...accelerated, mossOrdinarySampling: sampling ?? null,
    // The flow modes condition on the active negative prompt and run the active MOSS options (SLG,
    // skipped layers, training shift), so those stay as saved. Only DMD's fixed step codes, which
    // use none of them, bring back the inactive ordinary ones.
    ...(flow ? { negativePrompt: defaults.negativePrompt ?? controls.negativePrompt } : {}),
    mossImage: flow ? { ...active } : { ...options, acceleration: active.acceleration ?? "off" },
  } };
}
// Every optional package a request runs on, acceleration first. An edit loads the edit adapter beside
// the 4-step, 8-step or DMD2 LoRA it selects.
export function mossComponentPurposes(options, mode) {
  const edit = mode === "edit_image";
  // An edit never runs DMD's fixed step codes (it has no edit sampler), so it needs none of their files.
  const acceleration = mossFlowSampling(options) ? `moss_${options.acceleration}`
    : mossAccelerated(options) && !edit ? `moss_dmd_${options.acceleration}` : null;
  return [acceleration, edit ? "moss_image_edit" : null].filter(Boolean);
}
export function mossComponentPurpose(options, mode) {
  if (mode === "edit_image") return "moss_image_edit";
  return mossComponentPurposes(options)[0] ?? null;
}
// What the studio's 8-step and 4-step options select. 8-step starts with flow sampling: the original
// data-space sampler (`unmerged_bf16` / `full_fp32`) duplicates subjects above about 2 megapixels, so
// it runs only when a saved recipe names it or the user picks it in the Sampler menu.
export const mossAccelerationMode = "turbo8_bf16";
export const mossFourStepMode = "turbo4_bf16";
export const mossDmd2Mode = "dmd2_bf16";
// Whether the checkpoint declares the optional 8-step package the acceleration control selects: the
// catalog's `conditionalPurposes` (projected from the manifest's `conditionalComponents[].requiredFor`)
// carries that purpose. Base, SFT and their imported fine-tunes declare it.
export function mossAccelerationAvailable(model, mode) {
  const purpose = mossComponentPurpose({ acceleration: mossAccelerationMode }, mode);
  return Boolean(purpose && model?.conditionalPurposes?.[purpose]);
}
// The first package that is not installed, or ready when every one the request needs is.
export function mossComponentState(model, options, mode) {
  const purposes = mossComponentPurposes(options, mode);
  for (const purpose of purposes) {
    const component = model?.conditionalPurposes?.[purpose];
    const state = component?.blocked ? "blocked" : component?.installState ?? "missing";
    if (state !== "installed") return { ready: false, purpose, state };
  }
  return { ready: true, purpose: purposes[0] ?? null, state: "installed" };
}
export function mossEditControlsError({ steps, guidanceScale, schedulerShift, max_sequence_length = 4096, training_shift = 1 }) {
  if (steps != null && steps !== "" && (!Number.isInteger(Number(steps)) || Number(steps) < 1)) return "MOSS edit steps must be a positive integer.";
  if (guidanceScale != null && guidanceScale !== "" && (!Number.isFinite(Number(guidanceScale)) || Number(guidanceScale) < 0)) return "MOSS edit guidance must be a finite nonnegative number.";
  if (schedulerShift != null && schedulerShift !== "" && (!Number.isFinite(Number(schedulerShift)) || Number(schedulerShift) <= 0)) return "MOSS edit schedule shift must be a finite positive number.";
  if (!Number.isInteger(Number(max_sequence_length)) || Number(max_sequence_length) < 1 || Number(max_sequence_length) > 4096) return "MOSS edit context limit must be an integer in 1–4096.";
  if (!Number.isFinite(Number(training_shift)) || Number(training_shift) <= 0) return "MOSS training shift must be finite and positive.";
  return "";
}
export function mossEditWireOptions(options) {
  const value = { ...mossEditDefaults(), ...options };
  if (!Number.isInteger(value.reference_max_edge) || value.reference_max_edge < 16 || value.reference_max_edge > 4096) {
    throw new Error("MOSS edit reference maximum edge must be an integer in 16–4096.");
  }
  if (typeof value.use_kv_cache !== "boolean" || Object.keys(value).some((key) => !["reference_max_edge", "use_kv_cache"].includes(key))) {
    throw new Error("MOSS edit controls accept only reference_max_edge and boolean use_kv_cache.");
  }
  return value;
}
// The edit author's sampler and schedule. They are defaults: a request omits them so the engine keeps
// its exact author path, and any other choice rides the request.
export const MOSS_EDIT_SAMPLER = "euler";
export const MOSS_EDIT_SCHEDULER = "moss_training_grid";
const chosen = (value) => value !== "" && value != null && Number.isFinite(Number(value));
// Shared by Studio and the eager Library/editor builder without importing ordinary caption tooling.
// Edit takes every flow control text-to-image does: the 4-step, 8-step and DMD2 LoRAs (with their own
// steps, CFG and shift), any sampler and schedule, skipped layers and SLG. Only DMD's fixed step codes
// have no edit sampler, so they never ride an edit.
export function buildMossEditJobAdvanced(state) {
  const requested = state.mossImage?.acceleration ?? "off";
  const acceleration = mossLegacyDmd({ acceleration: requested }) ? "off" : requested;
  const accelerated = acceleration !== "off";
  const accelSteps = state.mossDmdSteps ?? (mossFourStep({ acceleration }) ? 4 : 8);
  // Off, the author's Euler on the training grid is the engine's own edit path; an accelerated LoRA
  // has its own defaults, so there every explicit choice rides.
  const pick = (value, author) => value && value !== "default" && (accelerated || value !== author) ? value : null;
  const sampler = pick(state.sampler, MOSS_EDIT_SAMPLER);
  const scheduler = pick(state.scheduler, MOSS_EDIT_SCHEDULER);
  return {
    resolution: state.resolution,
    mossImage: {
      acceleration,
      max_sequence_length: state.mossImage?.max_sequence_length ?? 4096,
      training_shift: state.mossImage?.training_shift ?? 1,
      uncond_skip_layers: state.mossImage?.uncond_skip_layers ?? [],
      // Skipped layers carry the window the state holds (fresh state has 0-0.5); a restored setting
      // without one keeps the omission, which follows SLG's window or the whole run. With no skipped
      // layers the edit's default request stays as it was.
      ...(state.mossImage?.uncond_skip_layers?.length ? Object.fromEntries(["uncond_skip_start", "uncond_skip_stop"]
        .filter((key) => state.mossImage[key] != null).map((key) => [key, state.mossImage[key]])) : {}),
      ...(state.mossImage?.slg ? { slg: state.mossImage.slg } : {}),
    },
    ...(sampler ? { sampler } : {}),
    ...(scheduler ? { scheduler } : {}),
    mossImageEdit: mossEditWireOptions(state.mossImageEdit),
    ...(state.mossImageAdvanced || state.mossPromptBatch?.length ? { mossImageAdvanced: mossAdvancedWire(state.mossImageAdvanced ?? { output: "images" }) } : {}),
    ...(state.mossPromptBatch?.length ? { promptBatch: state.mossPromptBatch.slice() } : {}),
    // An accelerated edit leaves a blank CFG or shift to the LoRA's own default (CFG 1, its shift).
    ...(accelerated ? {
      steps: Number(accelSteps),
      ...(chosen(state.mossAccelGuidance) ? { guidanceScale: Number(state.mossAccelGuidance) } : {}),
      ...(chosen(state.mossAccelShift) ? { schedulerShift: Number(state.mossAccelShift) } : {}),
    } : {
      steps: state.stepsOverride === "" || state.stepsOverride == null ? 30 : Number(state.stepsOverride),
      guidanceScale: state.guidanceOverride === "" || state.guidanceOverride == null ? 4 : Number(state.guidanceOverride),
      schedulerShift: state.schedulerShift == null || state.schedulerShift === "" ? 5 : Number(state.schedulerShift),
    }),
    // Effective native rows replay directly; a scalar raw Style prompt cannot describe the batch.
    ...(state.styleId ? { styleId: state.styleId, ...(state.styleUserPrompt === null ? {} : { stylePrompt: state.styleUserPrompt ?? "" }) } : {}),
  };
}
// References are semantic slots. Repeating an asset intentionally occupies multiple slots.
export function mossEditReferenceIds({ referenceAssetIds = [], sourceAssetId, referenceAssetId }) {
  const ids = [...referenceAssetIds];
  for (const alias of [referenceAssetId, sourceAssetId]) {
    if (alias == null || alias === "") continue;
    if (!ids.length) ids.push(alias);
    else if (ids[0] !== alias) throw new Error("Source/reference aliases conflict with the first ordered MOSS reference.");
  }
  if (!ids.length || ids.length > 4 || ids.some((id) => typeof id !== "string" || !id || id.trim() !== id)) {
    throw new Error("MOSS editing requires 1–4 ordered image references.");
  }
  return ids;
}
