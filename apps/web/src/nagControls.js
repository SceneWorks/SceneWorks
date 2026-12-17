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

const isObject = (value) => Boolean(value) && typeof value === "object" && !Array.isArray(value);

const declaredCapability = (capability) =>
  Number.isFinite(capability?.defaultGuidance) && Number.isFinite(capability?.cfgOffGuidance)
    ? capability
    : null;

// The `advanced` options that select a checkpoint variant (sceneworks-options
// `nag::CHECKPOINT_VARIANT_FIELDS`); a `model.nagVariants.field` outside this list selects nothing.
export const CHECKPOINT_VARIANT_FIELDS = ["transformerVariant"];

// The checkpoint variant the studio selects on a model whose engines declare NAG per variant
// (`model.nagVariants`, SW-7523: projected from the capability export's `checkpoint_variants`), or
// null for a model without variants. `selectedVariants` maps each selecting option to the studio's
// current value (`{ transformerVariant }`); an unset one takes the declared default. `facts` is the
// variant's own `{ nag, nagModes }`, null for a value the model does not declare. The same rule as
// the server's `nag::nag_variant_selection`; no model id decides it.
export function nagVariantForModel(model, selectedVariants) {
  const variants = model?.nagVariants;
  if (!isObject(variants) || !CHECKPOINT_VARIANT_FIELDS.includes(variants.field)) return null;
  const authored = selectedVariants?.[variants.field];
  const value = authored == null ? variants.default : typeof authored === "string" ? authored.trim() : JSON.stringify(authored);
  const facts = isObject(variants.variants) && isObject(variants.variants[value]) ? variants.variants[value] : null;
  return { field: variants.field, value, facts };
}

// Whether the model declares `field` as the checkpoint-variant option that selects its NAG facts
// (`model.nagVariants.field`). A studio sends such an option whenever the model declares it, so the
// variant the server validates NAG against is always the one the request names.
export function declaresNagVariantField(model, field) {
  return CHECKPOINT_VARIANT_FIELDS.includes(field) && model?.nagVariants?.field === field;
}

// The `selectedVariants` for `nagVariantForModel`, read from the checkpoint-variant options the
// outgoing request actually carries (`advanced`): `{ [model.nagVariants.field]: value }`, with null
// when the request omits the option (the server then applies the declared default), or `{}` for a
// model without variants. Deriving it from the request keeps the studio's NAG offer and the
// request it submits on the same variant; no model id or family decides it.
export function nagVariantSelection(model, advanced) {
  // Read each selecting option by name (one per CHECKPOINT_VARIANT_FIELDS entry) so the OptionSpec
  // source-coverage scan sees exactly these options.
  const carried = { transformerVariant: advanced?.transformerVariant };
  const field = model?.nagVariants?.field;
  if (!CHECKPOINT_VARIANT_FIELDS.includes(field)) return {};
  return { [field]: carried[field] ?? null };
}

// The selected checkpoint variant when it declares no NAG on any route (the server then refuses an
// active config naming the variant), else null.
export function nagVariantBlock(model, selectedVariants) {
  const variant = nagVariantForModel(model, selectedVariants);
  if (!variant) return null;
  const facts = variant.facts;
  const declares = Boolean(facts) && (declaredCapability(facts.nag) != null
    || (isObject(facts.nagModes) && Object.keys(facts.nagModes).length > 0));
  return declares ? null : variant;
}

// The declared capability, or null when the selected model's provider declares none. A video model
// declares NAG per mode (`model.nagModes[mode]`, the capability the server validates against); a
// mode missing there offers no NAG even when the model carries a representative `model.nag`. On a
// model that declares NAG per checkpoint variant, the facts are the selected variant's
// (`nagVariantForModel`), never the model's top-level ones.
export function nagCapabilityForModel(model, mode, selectedVariants) {
  const variant = nagVariantForModel(model, selectedVariants);
  // A declaration this client cannot read is refused by the server too: offer nothing.
  if (!variant && model?.nagVariants != null) return null;
  const source = variant ? variant.facts : model;
  const modes = source?.nagModes;
  const capability = isObject(modes) && mode != null ? modes[mode] : source?.nag;
  return declaredCapability(capability);
}

// Why the selected checkpoint variant cannot run NAG, for the NAG control's note.
export const nagVariantUnavailableReason = (variant) =>
  variant ? `NAG is not available with the selected checkpoint variant (${variant.value}).` : null;


// The strict-control carriers, in the order the refusal names them (sceneworks-options
// `nag::NAG_BLOCKING_CONDITIONING`). The control carriers send an image request to a dedicated
// control lane whose provider request carries no NAG; a pose set is refused on every model by design
// (the Qwen-Edit skeleton pose edit has no declared capability that would admit it without a model
// id). The server refuses active NAG beside any of them.
export const NAG_BLOCKING_CONDITIONING = ["poses", "controlMode", "controlImage", "controlWeights"];

// The `advanced` carrier ("advanced.poses", ...) that blocks NAG on this image request, or null when
// the route is left to the model's declared capability. The same request-shape rule as the server's
// `nag::nag_blocking_conditioning`; both are checked against the shared table
// crates/sceneworks-options/tests/fixtures/nag_route_cases.json. No model id and no mode decides it:
// reference, identity (character) and img2img inputs never block NAG on their own.
const MATERIAL_CARRIER = {
  // A non-empty (or malformed) pose set.
  poses: (value) => value != null && (!Array.isArray(value) || value.length > 0),
  // A non-blank (or malformed) control type.
  controlMode: (value) => value != null && !isBlank(value),
  controlImage: (value) => value != null,
  controlWeights: (value) => value != null,
};

export function nagBlockingConditioning(advanced) {
  // Read each carrier by name so the OptionSpec source-coverage scan sees exactly these options.
  const carriers = {
    poses: advanced?.poses,
    controlMode: advanced?.controlMode,
    controlImage: advanced?.controlImage,
    controlWeights: advanced?.controlWeights,
  };
  const blocking = NAG_BLOCKING_CONDITIONING.find((key) => MATERIAL_CARRIER[key](carriers[key]));
  return blocking ? `advanced.${blocking}` : null;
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
// valid inactive config), `error` the blocking reason. `blockedBy` names the strict-control carrier
// (`nagBlockingConditioning`) when that is why the route is unsupported; `blockedVariant` the
// selected checkpoint variant (`nagVariantBlock`) when it declares no NAG.
export function resolveNag({ options, capability, supported, blockedBy = null, blockedVariant = null, cfgOff, pagActive }) {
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
  if (!capability && blockedVariant) {
    return invalid(`NAG is not available with the selected checkpoint variant (${blockedVariant.value}). Turn NAG off or select a variant that supports it.`);
  }
  if (capability && !supported && blockedBy) {
    return invalid(`NAG cannot run with strict control conditioning (${blockedBy}). Turn NAG off or remove the pose/control input.`);
  }
  if (!capability || !supported) {
    return invalid("NAG is unavailable for this model or conditioning mode. Turn NAG off or select a supported route.");
  }
  if (!config.negativePrompt.trim()) return invalid("Enter a NAG negative prompt.");
  if (!cfgOff) return invalid(`NAG requires CFG off. Set all active guidance values to ${capability.cfgOffGuidance} or turn NAG off.`);
  if (pagActive) return invalid("NAG requires PAG off. Set PAG scale to 0 or turn NAG off.");
  return { block: config, preset: config, error: null };
}
