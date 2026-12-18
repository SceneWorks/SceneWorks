import { LOOP_CAPTIONER, LOOP_UTILITY_REPO } from "../loopUtility.js";
import { buildJoyCaptionPrompt, joyCaptionModel, parseCaptionTriggerWords } from "./joyCaptionPrompts.js";
import { boundedNumber, integerFromDraft } from "./drafts.js";

export function trainingCaptionJobPayload(settings) {
  const mode = settings.mode || "default";
  // Only the default mode sends a prompt: subject-only uses the worker's own prompt (the API
  // refuses a caller prompt alongside it) and trigger-only runs no captioner.
  const captionPrompt = mode === "default" ? String(settings.captionPrompt || buildJoyCaptionPrompt(settings)).trim() : "";
  return {
    captioner: settings.captioner === LOOP_CAPTIONER ? LOOP_CAPTIONER : "joy_caption",
    ...(settings.captioner === LOOP_CAPTIONER && mode !== "triggerOnly" ? { variant: settings.variant } : {}),
    mode,
    // The dialog's trigger words (sc-24829): the API fills them into every item without its own,
    // so trigger-only has words to write and default/subject-only captions get them prepended.
    triggerWords: parseCaptionTriggerWords(settings.triggerWords),
    modelNameOrPath: settings.captioner === LOOP_CAPTIONER
      ? LOOP_UTILITY_REPO
      : String(settings.modelNameOrPath ?? "").trim() || joyCaptionModel,
    recaption: Boolean(settings.recaption),
    requestedGpu: settings.requestedGpu || "auto",
    options: {
      captionType: settings.captionType,
      captionLength: settings.captionLength,
      extraOptions: settings.extraOptions,
      nameInput: String(settings.nameInput ?? "").trim(),
      temperature: boundedNumber(settings.temperature, 0.6, 0, 2),
      topP: boundedNumber(settings.topP, 0.9, 0, 1),
      maxNewTokens: integerFromDraft(settings.maxNewTokens, 256, 1, 1024),
      captionPrompt,
      lowVram: Boolean(settings.lowVram),
    },
  };
}
