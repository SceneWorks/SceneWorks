// Prompt Builder output in the target model's format (SW-7474, feature SW-F401 E9/E11).
//
// Pure and React-free. `formatPrompt(build, catalog, model)` turns a build into the text the
// builder returns to the studio, for the model the studio has selected: the builder's preview,
// Copy and Replace/Append all call it. Batch Roulette does not call it yet; SW-7478 switches its
// `promptOf` from `assemblePrompt` to `formatPrompt` at integration (and removes `assemblePrompt`).
// Every wording comes from the build's subject variant (`catalogView`).
//
// - natural-language models get the steps' phrases, comma-joined in step order;
// - tag-style models (`captionStyle: "tags"`) get each picked option's tag form;
// - structured-prompt models (`structuredPrompt`) get directive lines (`Subject: …`, `Style: …`)
//   keyed with the directive names styleComposer.js parses, so the studio's own style and
//   appearance composition merges into them instead of wrapping them as prose.
//
// A hand-edited step is the user's text and is used as written in every format.
//
// Camera, film, look and lighting options come from the appearance catalog, which words each entry
// per model profile; the builder catalog resolves them in the default profile, so this module
// swaps in the target model's wording (and, like the studios' appearance recipes, keeps their
// negatives only for a profile that takes negatives).
//
// The picked options' negative phrases are collected into `negative`; the studio writes them into
// its negative prompt box when it has one.
import { appearanceProfile, APPEARANCE_CATALOG } from "../../data/appearanceCatalog.js";
import { imagePromptCharLimit, promptCharCount } from "../../imagePromptLimit.js";
import { isStepEdited, joinablePhrase, selectedOptionIds } from "./buildState.js";
import { catalogView, DEFAULT_APPEARANCE_PROFILE, VARIANT_STEP_IDS } from "./catalog.js";
import { PROMPT_FORMAT_DIRECTIVES, PROMPT_FORMAT_PHRASES, PROMPT_FORMAT_TAGS } from "./returnPrompt.js";

export { PROMPT_FORMAT_DIRECTIVES, PROMPT_FORMAT_PHRASES, PROMPT_FORMAT_TAGS };

// The category whose options name the subject ("a man in his thirties"). Without a pick there, the
// subject noun leads the Subject text so a build of hair, pose and clothing still says who it is.
export const SUBJECT_NOUN_CATEGORY_ID = "subject-age";
const SUBJECT_STEP_ID = "subject";
const SUBJECT_NOUNS = Object.freeze({
  man: { phrase: "a man", tag: "man" },
  woman: { phrase: "a woman", tag: "woman" },
  person: { phrase: "a person", tag: "person" },
});

// Directive section per step (E9). Every Subject category (age, build, skin and skin detail, hair,
// hair colour, facial hair, eyes, lips, ethnicity) and every Clothing category (outfit, footwear,
// headwear, eyewear, jewelry, bags, gloves, scarves, belts, watches) describes the subject, so both
// steps write the Subject line; every Pose category (body pose, expression, orientation, gaze,
// hands, legs) writes Action. Camera and light splits per category below. A step this table does
// not know writes a Description line.
const STEP_DIRECTIVES = Object.freeze({
  subject: "Subject",
  pose: "Action",
  clothing: "Subject",
  style: "Style",
  environment: "Environment",
  "camera-light": "Camera",
});
const CATEGORY_DIRECTIVES = Object.freeze({
  "camera-shot-size": "Composition",
  "camera-angle": "Angle",
});
const APPEARANCE_AXIS_DIRECTIVES = Object.freeze({ camera: "Camera", film: "Film", look: "Look", lighting: "Lighting" });

const appearanceEntryById = new Map(APPEARANCE_CATALOG.entries.map((entry) => [entry.id, entry]));

// The output format a model takes. Mirrors the studios' own reading of the catalog fields
// (ImageStudio's `structuredPromptModel` / `tagConventionModel`, appearanceCatalog's profile gate).
export function promptFormatForModel(model) {
  if (model?.structuredPrompt || model?.captionStyle === "structured") return PROMPT_FORMAT_DIRECTIVES;
  if (model?.captionStyle === "tags") return PROMPT_FORMAT_TAGS;
  return PROMPT_FORMAT_PHRASES;
}

// The longest prompt the model's request may carry, in characters (imagePromptLimit.js mirrors the
// server's bound; a video or character model without a declared window gets the 4,000 default).
// Null when there is no target model to measure against.
export function promptLimitForModel(model) {
  return model ? imagePromptCharLimit(model) : null;
}

// An appearance option's wording and negative in the model's profile; any other option as resolved.
function optionText(option, profile) {
  if (option.source?.catalog !== "appearance") return { phrase: option.phrase, tag: option.tag, negative: option.negative };
  const entry = appearanceEntryById.get(option.source.id);
  const name = profile ?? DEFAULT_APPEARANCE_PROFILE;
  const variant = entry?.variants?.[name];
  const takesNegative = APPEARANCE_CATALOG.profiles[name]?.negative === true;
  const negative = variant ? variant.negative : option.negative;
  return {
    phrase: String(variant?.prompt ?? "").trim() || option.phrase,
    tag: option.tag,
    negative: takesNegative ? String(negative ?? "").trim() : "",
  };
}

/**
 * The directive key a pick writes under: by step, and for Camera and light by category (shot size
 * is Composition, camera angle is Angle, appearance entries take their axis: Camera, Film, Look or
 * Lighting). Without a category (a hand-edited step's text) the step's own key is used, Camera for
 * Camera and light. Every key is one of styleComposer.js `STYLE_DIRECTIVE_KEYS`.
 */
export function directiveKeyFor(stepId, categoryId = null, option = null) {
  if (stepId !== "camera-light" || !categoryId) return STEP_DIRECTIVES[stepId] ?? "Description";
  if (CATEGORY_DIRECTIVES[categoryId]) return CATEGORY_DIRECTIVES[categoryId];
  if (option?.source?.catalog === "appearance") {
    return APPEARANCE_AXIS_DIRECTIVES[appearanceEntryById.get(option.source.id)?.axis] ?? "Camera";
  }
  return "Camera";
}

// One directive line's content: a single line, so the parser never reads a wrapped part as prose.
function oneLine(text) {
  return String(text ?? "").replace(/\s*[\r\n]+\s*/g, " ").trim();
}

function uniqueJoin(parts, caseless) {
  const seen = new Set();
  const kept = [];
  for (const part of parts.map(joinablePhrase).filter(Boolean)) {
    const key = caseless ? part.toLowerCase() : part;
    if (seen.has(key)) continue;
    seen.add(key);
    kept.push(part);
  }
  return kept.join(", ");
}

/**
 * Format a build for the target model. Returns `{ prompt, negative, format, length, limit }`:
 * `prompt` is the text to return, `negative` the picked options' negative phrases (deduped,
 * comma-joined, "" when none), `format` one of the PROMPT_FORMAT_* values, `length` the prompt's
 * length in characters (Unicode scalar values, as the server counts) and `limit` the model's
 * prompt limit in characters, or null when no model is given.
 */
export function formatPrompt(build, catalog, model) {
  const format = promptFormatForModel(model);
  const profile = appearanceProfile(model);
  const view = catalogView(catalog, build.variant);
  const useTags = format === PROMPT_FORMAT_TAGS;
  // Ordered `{ key, parts }` sections: one per step, except directives, which merge steps that
  // share a key (Subject and Clothing) and split Camera and light per category.
  const sections = [];
  const section = (key) => {
    let found = sections.find((item) => item.key === key);
    if (!found) sections.push((found = { key, parts: [] }));
    return found;
  };
  const negatives = [];
  const noun = SUBJECT_NOUNS[build.variant] ?? SUBJECT_NOUNS.person;
  const nounPattern = new RegExp(`\\b${useTags ? noun.tag : noun.phrase}\\b`, "i");
  let subjectPartsIndex = -1;
  let subjectContent = false;
  let subjectNamed = false;
  for (const step of view.steps) {
    const edited = isStepEdited(build, step.id);
    const stepKey = format === PROMPT_FORMAT_DIRECTIVES ? directiveKeyFor(step.id) : step.id;
    if (step.id === SUBJECT_STEP_ID) {
      subjectNamed ||= edited || Boolean(selectedOptionIds(build, SUBJECT_NOUN_CATEGORY_ID).length);
      subjectPartsIndex = section(stepKey).parts.length;
    }
    let stepHasText = false;
    const editedText = edited ? String(build.edits[step.id]).trim() : "";
    if (edited) {
      const text = format === PROMPT_FORMAT_DIRECTIVES ? oneLine(editedText) : editedText;
      if (joinablePhrase(text)) {
        section(stepKey).parts.push(text);
        stepHasText = true;
      }
      // Hand-edited Subject, Pose or Clothing text that already names the subject ("a man") needs
      // no subject noun in front of it.
      if (VARIANT_STEP_IDS.includes(step.id) && nounPattern.test(editedText)) subjectNamed = true;
    }
    for (const category of step.categories) {
      for (const optionId of selectedOptionIds(build, category.id)) {
        const option = category.options.find((item) => item.id === optionId);
        if (!option) continue;
        const text = optionText(option, profile);
        // A hand-edited step keeps a pick's negative only while the edited text still holds that
        // pick's phrase or tag; a pick the user wrote out of the text no longer asks for it.
        if (text.negative && (!edited || [text.phrase, text.tag].some((words) => {
          const wording = joinablePhrase(words).toLowerCase();
          return wording && editedText.toLowerCase().includes(wording);
        }))) negatives.push(text.negative);
        if (edited) continue;
        const words = useTags ? text.tag || text.phrase : text.phrase;
        if (!joinablePhrase(words)) continue;
        const key = format === PROMPT_FORMAT_DIRECTIVES ? directiveKeyFor(step.id, category.id, option) : stepKey;
        section(key).parts.push(words);
        stepHasText = true;
      }
    }
    if (stepHasText && VARIANT_STEP_IDS.includes(step.id)) subjectContent = true;
  }
  if (subjectContent && !subjectNamed && subjectPartsIndex >= 0) {
    const key = format === PROMPT_FORMAT_DIRECTIVES ? STEP_DIRECTIVES[SUBJECT_STEP_ID] : SUBJECT_STEP_ID;
    section(key).parts.splice(subjectPartsIndex, 0, useTags ? noun.tag : noun.phrase);
  }

  let prompt;
  if (format === PROMPT_FORMAT_DIRECTIVES) {
    prompt = sections
      .map(({ key, parts }) => [key, parts.map(joinablePhrase).filter(Boolean).join(", ")])
      .filter(([, text]) => text)
      .map(([key, text]) => `${key}: ${text}`)
      .join("\n");
  } else {
    prompt = uniqueJoin(sections.flatMap((item) => item.parts), useTags);
  }
  return {
    prompt,
    negative: uniqueJoin(negatives, true),
    format,
    length: promptCharCount(prompt),
    limit: promptLimitForModel(model),
  };
}
