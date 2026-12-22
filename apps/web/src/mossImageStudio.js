// Image Studio's MOSS acceleration menus. Kept out of mossImage.js, which loads with the app shell,
// because only the lazily loaded studio and Image Editor use them.
import { isMossImage, mossAccelerated, mossDmd2, mossDmd2Mode, mossDmd2Sampling, mossEightStep, mossFourStep, mossLegacyDmd, mossAccelerationMode, mossFourStepMode, MOSS_EDIT_SAMPLER, MOSS_EDIT_SCHEDULER } from "./mossImage.js";
import { mossComponentPurpose } from "./mossImageComponents.js";
export { mossDmd2Sampling } from "./mossImage.js";
// The flow shift DMD2 was distilled on (e^1.5), its default; the engine's MOSS_DMD2_SHIFT.
export const MOSS_DMD2_SHIFT = 4.481689;
// In DMD2 mode the "default" schedule is the one the LoRA was distilled on.
export const MOSS_DMD2_SCHEDULE_LABEL = "DMD2 schedule (recommended)";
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
// The precisions the checkpoint declares a package for, within the selected distillation. Fewer than
// two leaves nothing to choose.
export function mossPrecisionChoices(model, options) {
  const values = mossFourStep(options) ? ["turbo4_bf16", "turbo4_fp32"]
    : mossLegacyDmd(options) ? ["unmerged_bf16", "full_fp32"]
      : mossEightStep(options) ? ["turbo8_bf16", "turbo8_fp32"] : [];
  return [
    { value: values[0], label: "Standard precision · less memory" },
    { value: values[1], label: "Full precision · more memory" },
  ].filter(({ value }) => value && mossAccelerationDeclared(model, value));
}
// What selecting `acceleration` changes about an accelerated render's own steps and shift.
export function mossAccelerationStepPatch({ acceleration: before, mossDmdSteps }, acceleration) {
  if (acceleration === before || acceleration === "off") return {};
  const [current, next] = [{ acceleration: before }, { acceleration }];
  const patch = {};
  // Changing precision or sampling within one distillation keeps its step count.
  if (![mossEightStep, mossFourStep].some((same) => same(current) && same(next))) {
    patch.mossDmdSteps = mossFourStep(next) ? 4 : 8;
  } else if (mossLegacyDmd(next) && !(Number(mossDmdSteps) >= 1 && Number(mossDmdSteps) <= 8)) {
    // The original DMD sampler runs only its trained prefixes (1-8 steps); a longer flow count
    // chosen under the 8-step LoRA comes back to its full eight.
    patch.mossDmdSteps = 8;
  }
  // DMD2 was distilled on its own shift; a shift chosen for the other LoRAs does not carry over.
  if (mossDmd2(current) !== mossDmd2(next)) patch.mossAccelShift = null;
  return patch;
}
// What it changes about the sampler and schedule. A new 8-step selection starts from Euler on the
// model's scheduler, and DMD2 from the sampler and schedule it was distilled on, whatever ordinary
// sampling used; leaving them puts the ordinary choices back.
export function mossAccelerationSamplingPatch({ acceleration: before, sampler, scheduler, mossOrdinarySampling }, acceleration, flowScheduler) {
  const startsFrom = (options) => mossDmd2(options) ? mossDmd2Sampling
    : mossEightStep(options) ? { sampler: "euler", scheduler: flowScheduler } : null;
  const [from, to] = [startsFrom({ acceleration: before }), startsFrom({ acceleration })];
  if (to && (!from || mossDmd2({ acceleration: before }) !== mossDmd2({ acceleration }))) {
    return { ...to, ...(from ? {} : { mossOrdinarySampling: { sampler, scheduler } }) };
  }
  return from && !to && mossOrdinarySampling ? { ...mossOrdinarySampling, mossOrdinarySampling: null } : {};
}
