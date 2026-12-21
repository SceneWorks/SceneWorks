import { isMossImage } from "./mossImageIdentity.js";
export { isMossImage, isMossEdit } from "./mossImageIdentity.js";
import { mossAdvancedWire } from "./mossImageAdvanced.js";
// Product wire spelling follows gen-core::moss_image::MossImageOptions.
export const mossDefaults = () => ({ acceleration: "off", max_sequence_length: 4096 });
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
  const value = { ...mossDefaults(), ...options };
  // Shared Studio PAG controls govern outgoing PAG via top-level `advanced.pag`.
  delete value.pag;
  if (mossAccelerated(value)) {
    delete value.training_shift;
    delete value.uncond_skip_layers;
    delete value.slg;
  }
  return value;
}
// Hydrate inactive ordinary controls through the same state setters/snapshots as
// active controls, so selecting None restores the author's previous settings.
export function mossPresetWithOrdinarySettings(preset) {
  const ordinary = preset?.defaults?.mossOrdinarySettings;
  if (!ordinary) return preset;
  // `sampling` is restored on switching Off; the preset's own sampler stays the active one.
  const { options, sampling, ...controls } = ordinary;
  return { ...preset, defaults: { ...preset.defaults, ...controls, mossOrdinarySampling: sampling ?? null,
    mossImage: { ...options, acceleration: preset.defaults.mossImage?.acceleration ?? "off" },
  } };
}
export function mossComponentPurpose(options, mode) {
  if (mode === "edit_image") return "moss_image_edit";
  if (mossFlowSampling(options)) return `moss_${options.acceleration}`;
  return mossAccelerated(options) ? `moss_dmd_${options.acceleration}` : null;
}
// What the studio's 8-step and 4-step options select. 8-step starts with flow sampling: the original
// data-space sampler (`unmerged_bf16` / `full_fp32`) duplicates subjects above about 2 megapixels, so
// it runs only when a saved recipe names it or the user picks it in the Sampler menu.
export const mossAccelerationMode = "turbo8_bf16";
export const mossFourStepMode = "turbo4_bf16";
export const mossDmd2Mode = "dmd2_bf16";
// The sampler each accelerated mode starts from; a "default" scheduler is the mode's own schedule.
export const mossDmd2Sampling = { sampler: "lcm", scheduler: "default" };
// DMD2 adds its own schedule to the model's scheduler menu, as "default". The menu comes from the
// active backend's limits when the entry has them (an imported checkpoint does), so add it there too.
export function mossSamplingModel(model, options) {
  if (!isMossImage(model) || !mossDmd2(options)) return model;
  const withDefault = (limits) => {
    const schedulers = limits?.schedulers;
    return Array.isArray(schedulers) && !schedulers.includes("default")
      ? { ...limits, schedulers: ["default", ...schedulers] } : limits;
  };
  let next = model;
  if (withDefault(model.limits) !== model.limits) next = { ...next, limits: withDefault(model.limits) };
  for (const backend of ["mlx", "candle"]) {
    const lane = model[backend];
    if (withDefault(lane?.limits) !== lane?.limits) next = { ...next, [backend]: { ...lane, limits: withDefault(lane.limits) } };
  }
  return next;
}
// The acceleration menu: what the checkpoint's catalog entry declares a package for.
export const mossAccelerationChoices = (model) => [
  { value: mossAccelerationMode, label: "8-step", name: "8-step" },
  { value: mossDmd2Mode, label: "8-step DMD2 (data-archetype)", name: "DMD2" },
  { value: mossFourStepMode, label: "4-step", name: "4-step" },
].filter(({ value }) => model?.conditionalPurposes?.[mossComponentPurpose({ acceleration: value })]);
// Whether the checkpoint declares the package an acceleration value runs on. Imported weights declare
// no full-precision (FP32) package, and the engine refuses FP32 acceleration on them.
export const mossAccelerationDeclared = (model, acceleration) =>
  Boolean(model?.conditionalPurposes?.[mossComponentPurpose({ acceleration })]);
export const mossAccelerationChoice = (options) => mossDmd2(options) ? mossDmd2Mode
  : mossFourStep(options) ? mossFourStepMode : mossAccelerated(options) ? mossAccelerationMode : "off";
// Whether the checkpoint declares the optional 8-step package the acceleration control selects: the
// catalog's `conditionalPurposes` (projected from the manifest's `conditionalComponents[].requiredFor`)
// carries that purpose. Base, SFT and their imported fine-tunes declare it.
export function mossAccelerationAvailable(model, mode) {
  const purpose = mossComponentPurpose({ acceleration: mossAccelerationMode }, mode);
  return Boolean(purpose && model?.conditionalPurposes?.[purpose]);
}
export function mossComponentState(model, options, mode) {
  const purpose = mossComponentPurpose(options, mode);
  if (!purpose) return { ready: true, purpose: null, state: "installed" };
  const component = model?.conditionalPurposes?.[purpose];
  const state = component?.blocked ? "blocked" : component?.installState ?? "missing";
  return { ready: state === "installed", purpose, state };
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
// Shared by Studio and the eager Library/editor builder without importing ordinary caption tooling.
export function buildMossEditJobAdvanced(state) {
  return {
    resolution: state.resolution,
    mossImage: { acceleration: "off", max_sequence_length: state.mossImage?.max_sequence_length ?? 4096, training_shift: state.mossImage?.training_shift ?? 1, uncond_skip_layers: [] },
    mossImageEdit: mossEditWireOptions(state.mossImageEdit),
    ...(state.mossImageAdvanced || state.mossPromptBatch?.length ? { mossImageAdvanced: mossAdvancedWire(state.mossImageAdvanced ?? { output: "images" }) } : {}),
    ...(state.mossPromptBatch?.length ? { promptBatch: state.mossPromptBatch.slice() } : {}),
    steps: state.stepsOverride === "" || state.stepsOverride == null ? 30 : Number(state.stepsOverride),
    guidanceScale: state.guidanceOverride === "" || state.guidanceOverride == null ? 4 : Number(state.guidanceOverride),
    schedulerShift: state.schedulerShift == null || state.schedulerShift === "" ? 5 : Number(state.schedulerShift),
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
