// The Image Editor's MOSS edit settings: every sampling and guidance control Image Studio offers a
// MOSS edit, held as one flat object, and what they resolve to for the request (SW-7610).
import { mossAdvancedDefaults } from "./mossImageAdvanced.js";
import {
  mossAccelerated, mossDmd2, mossEditControlsError, mossEditGenerationDefaults, mossFourStep,
  MOSS_EDIT_SAMPLER, MOSS_EDIT_SCHEDULER, MOSS_UNCOND_SKIP_WINDOW,
} from "./mossImage.js";
import { MOSS_DMD2_SHIFT, mossAccelerationChoice, mossAccelerationDeclared } from "./mossImageStudio.js";
import { nagCapabilityForModel, nagDefaults, nagGuidanceOff, resolveNag } from "./nagControls.js";
import { pagDefaults, resolvePag } from "./pagControls.js";

// The edit author's settings, as Image Studio starts an edit. The skip window waits for skip layers,
// and nothing here changes the request until it is set.
export const mossEditorDefaults = () => ({
  ...mossEditGenerationDefaults(),
  ...MOSS_UNCOND_SKIP_WINDOW,
  acceleration: "off",
  max_sequence_length: 4096,
  training_shift: 1,
  uncond_skip_layers: [],
  slg: null,
  sampler: MOSS_EDIT_SAMPLER,
  scheduler: MOSS_EDIT_SCHEDULER,
  // An accelerated edit keeps its own steps, CFG and shift, so switching it off brings back the others.
  mossDmdSteps: 8,
  mossAccelGuidance: "",
  mossAccelShift: null,
  mossOrdinarySampling: null,
  pag: pagDefaults(),
  nag: nagDefaults(),
  negativePrompt: "",
  mossImageAdvanced: mossAdvancedDefaults(),
});

const ACCELERATION_NAMES = { turbo8_bf16: "8-step", dmd2_bf16: "DMD2", turbo4_bf16: "4-step" };
export const mossAccelerationName = (options) => ACCELERATION_NAMES[mossAccelerationChoice(options)] ?? "Acceleration";

// The steps, CFG and shift boxes edit whichever set the selected acceleration runs.
export const mossEditGeneration = (settings) => mossAccelerated(settings)
  ? { ...settings, steps: settings.mossDmdSteps, guidanceScale: settings.mossAccelGuidance, schedulerShift: settings.mossAccelShift ?? "" }
  : settings;
export const withMossEditGeneration = (settings, next) => mossAccelerated(settings)
  ? {
    ...next,
    steps: settings.steps, guidanceScale: settings.guidanceScale, schedulerShift: settings.schedulerShift,
    mossDmdSteps: next.steps, mossAccelGuidance: next.guidanceScale,
    mossAccelShift: next.schedulerShift === "" ? null : next.schedulerShift,
  }
  : next;
// What a cleared box runs.
export function mossEditPlaceholders(settings) {
  if (!mossAccelerated(settings)) {
    const { steps, guidanceScale, schedulerShift } = mossEditGenerationDefaults();
    return { steps, guidanceScale, schedulerShift };
  }
  return { steps: mossFourStep(settings) ? 4 : 8, guidanceScale: 1, schedulerShift: mossDmd2(settings) ? MOSS_DMD2_SHIFT : 5 };
}

const layerList = (value) => value == null
  || (Array.isArray(value) && value.every((layer) => Number.isInteger(layer) && layer >= 0));

// `pag` and `nag` are the blocks to send (null when off); `error` is the first reason the edit cannot
// run as set; `pagError` is shown beside the PAG scale.
export function resolveMossEditSampling(model, settings) {
  const accelerated = mossAccelerated(settings);
  const { steps, guidanceScale, schedulerShift } = mossEditGeneration(settings);
  const { block: pag, error: pagError } = resolvePag({ model, options: settings.pag });
  const capability = nagCapabilityForModel(model);
  const { block: nag, error: nagError } = resolveNag({
    options: settings.nag,
    capability,
    supported: true,
    cfgOff: nagGuidanceOff(capability, guidanceScale, accelerated ? capability?.cfgOffGuidance : mossEditGenerationDefaults().guidanceScale),
    pagActive: Boolean(pag),
  });
  const undeclared = accelerated && !mossAccelerationDeclared(model, settings.acceleration)
    ? `This model has no ${mossAccelerationName(settings)} package. Choose another acceleration or Off.` : "";
  const layers = !layerList(settings.uncond_skip_layers) ? "Unconditional skip layers"
    : settings.slg && !layerList(settings.slg.layers) ? "SLG layers" : "";
  return {
    pag,
    nag,
    pagError,
    error: mossEditControlsError({ ...settings, steps, guidanceScale, schedulerShift })
      || undeclared
      || (layers ? `${layers} must be a list of block numbers, such as [22].` : "")
      || pagError || nagError || "",
  };
}
