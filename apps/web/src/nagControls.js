// Normalized Attention Guidance (NAG) controls shared by Image Studio and Video Studio (SW-7328,
// SW-7523). Everything here derives from the model's declared capability, `model.nag` (the provider's
// `NagCapability`, projected into the catalog by `ModelSpec::project()`); no model id decides
// whether NAG is offered. The wire object is `advanced.nag = { negativePrompt, phi, tau, alpha }`.
//
// NAG uses its own negative text and is independent of the ordinary CFG negative prompt: NAG runs
// with classifier-free guidance off, so it replaces the CFG negative on the routes that offer it.
import { f32Decimal } from "./f32.js";

export const NAG_FIELDS = [
  { key: "phi", label: "Phi", min: 0, max: 20, initial: "4.0" },
  { key: "tau", label: "Tau", min: 0.01, max: 20, initial: "2.5" },
  { key: "alpha", label: "Alpha", min: 0, max: 1, initial: "0.25" },
];

export const nagDefaults = () => ({
  enabled: false,
  negativePrompt: "",
  ...Object.fromEntries(NAG_FIELDS.map(({ key, initial }) => [key, initial])),
});

const isBlank = (value) => value === "" || value == null || (typeof value === "string" && value.trim() === "");

// The declared capability, or null when the selected model's provider declares none. A video model
// declares NAG per mode (`model.nagModes[mode]`, the capability the server validates against); a
// mode missing there offers no NAG even when the model carries a representative `model.nag`.
export function nagCapabilityForModel(model, mode) {
  const modes = model?.nagModes;
  const perMode = modes && typeof modes === "object" && !Array.isArray(modes);
  const capability = perMode && mode != null ? modes[mode] : model?.nag;
  return Number.isFinite(capability?.defaultGuidance) && Number.isFinite(capability?.cfgOffGuidance)
    ? capability
    : null;
}


// Whether one guidance value leaves classifier-free guidance off, mirroring the engine's
// `NagCapability::cfg_is_off`. A blank value takes `defaultGuidance` (the route default, or the CFG-off
// value of a regime whose sampler defaults CFG off). On a route whose `guidance` is a distilled
// embedding (`capability.guidance === "embedded"`, FLUX.1-style), the number is a network input and
// not CFG, so only the route default decides.
export function nagGuidanceOff(capability, value, defaultGuidance = capability?.defaultGuidance) {
  if (!capability) return false;
  const supplied = capability.guidance === "embedded" || isBlank(value) ? Number.NaN : Number(value);
  return (Number.isFinite(supplied) ? supplied : defaultGuidance) === capability.cfgOffGuidance;
}

// Presets and recipes record wire values. Present f32 round trips as their shortest equivalent
// decimal, including Tau at its lower bound.
export function nagFromRecipe(recorded) {
  const defaults = nagDefaults();
  if (!recorded || typeof recorded !== "object" || Array.isArray(recorded)) return defaults;
  return {
    ...defaults,
    enabled: true,
    negativePrompt: typeof recorded.negativePrompt === "string" ? recorded.negativePrompt : "",
    ...Object.fromEntries(NAG_FIELDS.map(({ key, initial }) => {
      const value = recorded[key];
      if (value == null) return [key, initial];
      const recordedFloat = typeof value === "number" && Math.fround(value) === value;
      return [key, String(recordedFloat ? f32Decimal(value) : value)];
    })),
  };
}

// `block` is the wire object to send (active NAG only), `preset` what a preset records (active or a
// valid inactive config), `error` the blocking reason.
export function resolveNag({ options, capability, supported, cfgOff, pagActive }) {
  const inactive = { block: null, preset: null, error: null };
  if (!options?.enabled) return inactive;
  const invalid = (error) => ({ ...inactive, error });
  const config = { negativePrompt: typeof options.negativePrompt === "string" ? options.negativePrompt : "" };
  for (const { key, label, min, max } of NAG_FIELDS) {
    const raw = options[key];
    const numeric = typeof raw === "string" || typeof raw === "number";
    const value = !numeric || isBlank(raw) ? Number.NaN : Number(raw);
    if (!Number.isFinite(value) || value < min || value > max) {
      return invalid(`NAG ${label} must be between ${min} and ${max}.`);
    }
    if (value !== 0 && Math.fround(value) === 0) {
      return invalid(`NAG ${label} is too small. Use 0 or a larger value.`);
    }
    config[key] = value;
  }
  if (config.phi === 0 || config.alpha === 0) {
    return { ...inactive, preset: capability && supported ? config : null };
  }
  if (!capability || !supported) {
    return invalid("NAG is unavailable for this model or conditioning mode. Turn NAG off or select a supported route.");
  }
  if (!config.negativePrompt.trim()) return invalid("Enter a NAG negative prompt.");
  if (!cfgOff) return invalid(`NAG requires CFG off. Set all active guidance values to ${capability.cfgOffGuidance} or turn NAG off.`);
  if (pagActive) return invalid("NAG requires PAG off. Set PAG scale to 0 or turn NAG off.");
  return { block: config, preset: config, error: null };
}
