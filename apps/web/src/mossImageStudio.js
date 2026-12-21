// Image Studio's MOSS acceleration menus. Kept out of mossImage.js, which loads with the app shell,
// because only the lazily loaded studio uses them.
import { isMossImage, mossAccelerated, mossDmd2, mossDmd2Mode, mossFourStep, mossAccelerationMode, mossFourStepMode, MOSS_EDIT_SAMPLER, MOSS_EDIT_SCHEDULER } from "./mossImage.js";
import { mossComponentPurpose } from "./mossImageComponents.js";
// The sampler each accelerated mode starts from; a "default" scheduler is the mode's own schedule.
export const mossDmd2Sampling = { sampler: "lcm", scheduler: "default" };
// The flow shift DMD2 was distilled on (e^1.5), its default; the engine's MOSS_DMD2_SHIFT.
export const MOSS_DMD2_SHIFT = 4.481689;
// DMD2 adds its own schedule to the model's scheduler menu, as "default". The menu comes from the
// active backend's limits when the entry has them (an imported checkpoint does), so add it there too.
// An unaccelerated edit starts from the edit author's Euler on the training grid, not the model's
// text-to-image choice; both stay changeable.
export function mossSamplingModel(model, options, mode) {
  if (isMossImage(model) && mode === "edit_image" && !mossAccelerated(options)) {
    return { ...model, defaults: { ...model.defaults, sampler: MOSS_EDIT_SAMPLER, scheduler: MOSS_EDIT_SCHEDULER } };
  }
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
