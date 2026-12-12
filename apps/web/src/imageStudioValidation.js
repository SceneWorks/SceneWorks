// The two CTA gates on Image Studio, in the app-wide validation vocabulary (epic 10644,
// sc-10649). Two independent buttons — single-image Generate and the prompt-batch Run —
// so two rule sets and two summaries. The batch panel's problems must never disable
// Generate, and vice versa.
//
// Both take pre-computed sub-results (presetValidation, validateCaption, missingKeys, …)
// rather than recomputing them: the screen already derives those for other uses, and a
// rule set is just the place they become blocking-or-not with a message. Pure functions
// of their inputs, so the requirement/error split is unit-testable.

import { presetLoraIssues } from "./generationValidation.js";
import { PROMPT_MAX_CHARS, promptBudget } from "./styleComposer.js";
import { issue } from "./validation/issues.js";

// The Iris restoration post-processing gate (sc-25683), shared by Generate and the batch Run: a
// refused plan blocks with its reason (the request is never silently changed); a still-loading
// preview is a silent requirement. `restorePlan` is null when no Iris pass is selected.
function restorePlanIssues(restorePlan) {
  if (restorePlan?.blocked) {
    return [
      issue.error(
        "upscale",
        restorePlan.error ? `Iris restoration cannot run: ${restorePlan.error}` : "Iris restoration cannot run as set.",
      ),
    ];
  }
  if (restorePlan && !restorePlan.ready) {
    return [issue.requirement("upscale", "Planning the Iris restoration…")];
  }
  return [];
}

// Single-image Generate. The conditions whose message already has a home stay OUT of
// here and remain plain gates in the button's `disabled` expression:
//   - a structured caption's field errors are listed inside StructuredPromptBuilder;
//   - a Mac capability block prints its own `.mac-gating-note`.
// What this surfaces is the preset/LoRA problems that used to be three separate
// `.inline-warning` paragraphs — now one chip row, one source with the button.
export function imageGenerateValidation({
  activeProject,
  structuredActive,
  captionHasContent,
  tensorConditioning = false,
  prompt,
  dimensionAdvice = null,
  mode,
  characterId,
  editSourceMissing = false,
  editLoraMissing = false,
  // sc-13133 / sc-13224: the COMPOSED outgoing prompt and whether a Style Catalog entry is active.
  // `composedPrompt` is the exact string that will be sent — the Subject:/Style: composition for a
  // prose model, or the style-injected re-serialized caption for a structured model — so the cap is
  // measured on IT, not the raw prompt field: a ~700–900 char style wrapped around a long-but-under-cap
  // prompt, or merged into a caption, can push past 4000.
  styleActive = false,
  composedPrompt = "",
  // The selected model's prompt ceiling (`imagePromptCharLimit`): 4000, or more for a model that
  // declares a long encoder window (MiniMax-H3-Image reads 4,096 tokens).
  promptCharLimit = PROMPT_MAX_CHARS,
  presetMissing = [],
  presetIncompatible = [],
  loraIncompatible = [],
  modelName,
  // Krea 2 multi-phase denoise (epic 13879 S5, sc-13885): pre-computed issues from
  // imageMultiPhase.multiPhaseIssues (an enabled-but-broken phase list blocks Generate with an
  // error). Empty when the editor is off or the model has no multi-phase lane.
  multiPhaseIssues = [],
  imageReferenceError = null,
  imageReferencePending = false,
  nagError = null,
  // Why the selected RefMods cannot render on this model (SW-7367), or null.
  refModError = null,
  // A restored alternate decoder cannot be reconciled or safely omitted until the platform
  // capability response identifies the active engine. Native selections never set this gate.
  decoderCapabilitiesPending = false,
  // Iris restoration post-processing (sc-25683): the planner preview's status when the Upscale pass
  // uses the Iris engine, else null. A refused plan blocks Generate with its reason (the request is
  // never silently changed); a still-loading preview is a silent requirement.
  restorePlan = null,
} = {}) {
  const issues = [];
  issues.push(...imageReferenceIssues(imageReferenceError, imageReferencePending));
  if (nagError) issues.push(issue.error("advanced.nag", nagError));
  if (refModError) issues.push(issue.error("refModIds", refModError));
  if (!activeProject) {
    issues.push(issue.requirement("project", "Open a project to generate"));
  }
  if (dimensionAdvice) issues.push(issue.error("width", dimensionAdvice));
  issues.push(...restorePlanIssues(restorePlan));
  // A structured model needs caption content; everyone else a plain prompt. Both are
  // "you haven't written it yet" — silent, the empty field speaks for itself.
  if (structuredActive) {
    if (!captionHasContent) {
      issues.push(issue.requirement("caption", "Describe your shot in the builder"));
    }
  } else if (!tensorConditioning && !prompt?.trim()) {
    issues.push(issue.requirement("prompt", "Write a prompt"));
  }
  // Composed-prompt budget guard (sc-13133 / sc-13224). ONLY when a style is active: styleless
  // behavior is unchanged (the raw prompt keeps whatever gating it had — the backend still bounds it,
  // but the studio doesn't pre-flag it). Applies to BOTH prose and structured models now that the
  // Style axis merges into a structured caption too (sc-13224): `composedPrompt` is the exact string
  // sent in either case, and injecting a style can push a caption over the cap. An error, not a silent
  // requirement: nothing else on the form explains why Generate is dead. The message names the actual
  // numbers and the two ways out.
  if (styleActive && composedPrompt) {
    const budget = promptBudget(composedPrompt, promptCharLimit);
    if (budget.over) {
      issues.push(
        issue.error(
          null,
          `Prompt with this style is ${budget.length}/${budget.max} characters — shorten your prompt or pick a shorter style.`,
        ),
      );
    }
  }
  if (mode === "character_image" && !characterId) {
    issues.push(issue.requirement("character", "Choose a character"));
  }
  // Edit mode needs a source image to edit — silent, the empty source picker is the affordance.
  if (editSourceMissing) {
    issues.push(issue.requirement("source", "Select a source image to edit"));
  }
  // A Krea-style edit LoRA that isn't downloaded yet (epic 10871): a silent gate — the edit
  // source band renders the actionable "required to edit — Download" note, so this only blocks
  // Generate without duplicating that message.
  if (editLoraMissing) {
    issues.push(issue.requirement("editLora", "Download the required edit LoRA to run edits"));
  }
  issues.push(...presetLoraIssues({ presetMissing, presetIncompatible, loraIncompatible, modelName }));
  // Multi-phase denoise problems (sc-13885) — already kinded (errors) by multiPhaseIssues.
  issues.push(...multiPhaseIssues);
  if (decoderCapabilitiesPending) {
    issues.push(
      issue.error(
        "decoder",
        "Waiting for engine capabilities before using the restored decoder.",
      ),
    );
  }
  return issues;
}

// The prompt-batch Run. The errors are pushed in the same priority order the batch panel
// has always shown them one at a time, so `summarize().surfaced[0]` is exactly the message
// that used to win the `? :` chain. An empty batch is a silent requirement; its "add a
// prompt" hint is an empty-state affordance the panel renders on its own.
export function imageBatchValidation({
  activeProject,
  imageReferenceError = null,
  imageReferencePending = false,
  nagError = null,
  batchStructuredExpandBlocked,
  batchTotal,
  missingKeys = [],
  groupIssues = [],
  dimensionAdvice = null,
  refModError = null,
  decoderCapabilitiesPending = false,
  // The Iris restoration post-processing plan status for EVERY distinct render size of the batch
  // (each prompt's own [WxH] directive or the Studio size), else null — a batch whose prompts would
  // be refused after their base image renders never starts.
  restorePlan = null,
} = {}) {
  const issues = [];
  issues.push(...imageReferenceIssues(imageReferenceError, imageReferencePending));
  if (nagError) issues.push(issue.error("advanced.nag", nagError));
  if (refModError) issues.push(issue.error("refModIds", refModError));
  if (!activeProject) {
    issues.push(issue.requirement("project", "Open a project to run a batch"));
  }
  issues.push(...restorePlanIssues(restorePlan));
  if (dimensionAdvice) issues.push(issue.error("width", dimensionAdvice));
  issues.push(...structuredBatchIssues(batchStructuredExpandBlocked));
  if (missingKeys.length) {
    issues.push(issue.error(null, `Fill in a value for ${missingKeys.map((key) => `{{${key}}}`).join(", ")} to run.`));
  }
  if (groupIssues.length) {
    issues.push(
      issue.error(
        null,
        `Give each ${groupIssues.map((group) => `{{${group.label}:…}}`).join(", ")} the same number of options to run.`,
      ),
    );
  }
  if (decoderCapabilitiesPending) {
    issues.push(
      issue.error(
        "decoder",
        "Waiting for engine capabilities before using the restored decoder.",
      ),
    );
  }
  if (batchTotal === 0) {
    issues.push(issue.requirement("prompts", "Add at least one prompt to run a batch."));
  }
  return issues;
}

function imageReferenceIssues(error, pending) {
  if (error) return [issue.error("imageReference", error)];
  if (pending) return [issue.requirement("imageReference", "Checking the reference image…")];
  return [];
}

function structuredBatchIssues(blocked) {
  return blocked ? [issue.error(null,
    "Batch on a structured-caption model needs the prompt-refiner model installed — it auto-writes a caption for each prompt.",
  )] : [];
}

export function imageDatasetBatchValidation({ generateDraft, datasetId, total, loading, error, tensorConditioning, batchStructuredExpandBlocked }) {
  // The visible field is always an instruction. Structured models expand it at run time;
  // their hidden caption builder and its style budget do not participate in admission.
  const issues = imageGenerateValidation({ ...generateDraft, structuredActive: false, dimensionAdvice: null,
    styleActive: generateDraft.structuredActive ? false : generateDraft.styleActive });
  issues.push(...structuredBatchIssues(batchStructuredExpandBlocked));
  if (!datasetId || !total) issues.push(issue.requirement("dataset", "Select a dataset containing images."));
  if (loading) issues.push(issue.requirement("dataset", "Loading dataset images…"));
  if (error) issues.push(issue.error("dataset", error));
  if (tensorConditioning) issues.push(issue.error("dataset", "Turn off Batch and clear tensor conditioning to edit dataset images with a prompt."));
  return issues;
}
