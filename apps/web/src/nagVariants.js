// Checkpoint-variant NAG selection (SW-7523) for a model whose engines declare NAG per checkpoint
// variant (`model.nagVariants`, projected from the capability export's `checkpoint_variants`). Only
// Video Studio sends a checkpoint-variant option, so these helpers live apart from the NAG controls
// Image Studio shares (`nagControls.js`) and stay out of the Image Studio route. Every rule matches
// the server's `nag::nag_variant_selection`; no model id or family decides it.
import { CHECKPOINT_VARIANT_FIELDS, nagCapabilityForModel, nagVariantForModel } from "./nagControls.js";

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
// request it submits on the same variant.
export function nagVariantSelection(model, advanced) {
  // Read each selecting option by name (one per CHECKPOINT_VARIANT_FIELDS entry) so the OptionSpec
  // source-coverage scan sees exactly these options.
  const carried = { transformerVariant: advanced?.transformerVariant };
  const field = model?.nagVariants?.field;
  if (!CHECKPOINT_VARIANT_FIELDS.includes(field)) return {};
  return { [field]: carried[field] ?? null };
}

// The selected checkpoint variant when it declares no NAG on any route (the server then refuses an
// active config naming the variant), else null. A variant's facts are `{ nag, nagModes }`: it
// declares NAG through a readable `nag` capability or any per-mode one.
export function nagVariantBlock(model, selectedVariants) {
  const variant = nagVariantForModel(model, selectedVariants);
  if (!variant) return null;
  const facts = variant.facts;
  const modes = facts?.nagModes;
  const declaresModes = Boolean(modes) && typeof modes === "object" && !Array.isArray(modes)
    && Object.keys(modes).length > 0;
  const declares = Boolean(facts) && (nagCapabilityForModel(facts) != null || declaresModes);
  return declares ? null : variant;
}

// Why the selected checkpoint variant cannot run NAG, for the NAG control's note.
export const nagVariantUnavailableReason = (variant) =>
  variant ? `NAG is not available with the selected checkpoint variant (${variant.value}).` : null;
