// Prompt Builder build state (SW-7472/SW-7475, feature SW-F401 E7/E8/E10).
//
// Pure and React-free so later items (Roulette, saved builds, batch) can reuse it.
// A build is plain serializable data:
//
//   { version: 1, variant: "man" | "woman" | "person",
//     selections: { [categoryId]: [optionId, ...] }, edits: { [stepId]: text } }
//
// `variant` is the subject variant (E7); every text the build produces uses that variant's
// wording (catalog.js `catalogView`). It was added to version 1 without a bump: the field is
// additive, and `normalizeBuild` gives a build without it the default variant. `normalizeBuild`
// refuses any other version rather than reading a newer save as version 1.
//
// `selections` keeps pick order within a category and has no empty arrays. A step listed in
// `edits` is hand-edited: its text belongs to the user. Picking an option in an edited step adds
// that option's phrase to the user's text; unpicking removes the phrase when it still appears as a
// whole comma-separated part. Every other step derives its text from its selections. Clearing a
// step drops both its selections and its edit.
//
// Every function takes the resolved catalog from catalog.js; none mutates its input.
import { catalogView, DEFAULT_SUBJECT_VARIANT, isSubjectVariant } from "./catalog.js";

export const PROMPT_BUILD_VERSION = 1;

export function emptyBuild(variant = DEFAULT_SUBJECT_VARIANT) {
  return { version: PROMPT_BUILD_VERSION, variant: isSubjectVariant(variant) ? variant : DEFAULT_SUBJECT_VARIANT, selections: {}, edits: {} };
}

function isPlainObject(value) {
  return Boolean(value) && typeof value === "object" && !Array.isArray(value);
}

// Why normalizeBuild dropped a stored pick.
export const DROP_UNKNOWN_CATEGORY = "unknown-category";
export const DROP_UNKNOWN_OPTION = "unknown-option";
export const DROP_NOT_IN_VARIANT = "not-in-variant";
export const DROP_SINGLE_SELECT = "single-select";

function optionTitle(catalog, categoryId, optionId) {
  return catalog.categoryById.get(categoryId)?.options.find((option) => option.id === optionId)?.title ?? optionId;
}

/**
 * Read stored or older build data against the catalog (SW-7477 persists through this). Returns
 * `{ build, dropped, unreadable }`:
 *
 * - `build` is always a well-formed build. A missing `version` is read as version 1 (the shape
 *   before variants); any other version this code does not know (a newer save) is not guessed at:
 *   `build` is fresh and `unreadable` holds a sentence the caller can show. Data that is not an
 *   object is unreadable the same way; `null` or `undefined` simply gives a fresh build.
 * - A missing or unknown variant becomes Person.
 * - Each selection keeps only ids that exist in its category and that the variant offers, in
 *   stored order without repeats; a single-select category keeps its first valid id. Edits keep
 *   string text for known steps.
 * - `dropped` lists every pick left out as `{ categoryId, optionId, title, reason }` (reason is
 *   one of the DROP_* constants; title comes from the catalog when the option exists).
 */
export function normalizeBuild(raw, catalog) {
  if (raw === null || raw === undefined) return { build: emptyBuild(), dropped: [], unreadable: null };
  if (!isPlainObject(raw)) {
    return { build: emptyBuild(), dropped: [], unreadable: "The saved build is not in a format Prompt Builder can read." };
  }
  if (raw.version !== undefined && raw.version !== PROMPT_BUILD_VERSION) {
    return {
      build: emptyBuild(),
      dropped: [],
      unreadable: `The saved build uses format version ${JSON.stringify(raw.version)}, which this version of SceneWorks cannot read.`,
    };
  }
  const build = emptyBuild(raw.variant);
  const view = catalogView(catalog, build.variant);
  const dropped = [];
  const drop = (categoryId, optionId, reason) => dropped.push({ categoryId, optionId, title: optionTitle(catalog, categoryId, optionId), reason });
  for (const [categoryId, ids] of Object.entries(isPlainObject(raw.selections) ? raw.selections : {})) {
    const stored = Array.isArray(ids) ? [...new Set(ids.filter((id) => typeof id === "string"))] : [];
    const category = catalog.categoryById.get(categoryId);
    if (!category) {
      for (const id of stored) drop(categoryId, id, DROP_UNKNOWN_CATEGORY);
      continue;
    }
    const offered = view.categoryById.get(categoryId)?.options ?? [];
    const kept = [];
    for (const id of stored) {
      if (!category.options.some((option) => option.id === id)) drop(categoryId, id, DROP_UNKNOWN_OPTION);
      else if (!offered.some((option) => option.id === id)) drop(categoryId, id, DROP_NOT_IN_VARIANT);
      else if (category.selection !== "multiple" && kept.length) drop(categoryId, id, DROP_SINGLE_SELECT);
      else kept.push(id);
    }
    if (kept.length) build.selections[categoryId] = kept;
  }
  for (const [stepId, text] of Object.entries(isPlainObject(raw.edits) ? raw.edits : {})) {
    if (typeof text === "string" && catalog.stepById.has(stepId)) build.edits[stepId] = text;
  }
  return { build, dropped, unreadable: null };
}

// A phrase as it joins a comma-separated prompt: trimmed, without trailing sentence punctuation.
export function joinablePhrase(phrase) {
  return String(phrase ?? "").trim().replace(/[\s.,;]+$/, "");
}

function joinPhrases(parts) {
  return parts.map(joinablePhrase).filter(Boolean).join(", ");
}

export function appendPhrase(text, phrase) {
  const addition = joinablePhrase(phrase);
  const current = String(text ?? "").replace(/\s+$/, "");
  if (!addition) return current;
  if (!current) return addition;
  return current.endsWith(",") ? `${current} ${addition}` : `${current}, ${addition}`;
}

// The index of the first occurrence of `target` that stands as a whole comma-separated part (start
// or a comma before it, end or a comma after it, case as stored), or -1. A match inside a longer
// word or a longer part of hand-typed text does not count. Phrases may themselves contain commas,
// so this matches on boundaries rather than splitting on commas.
function wholePartIndex(text, target) {
  let index = text.indexOf(target);
  while (index >= 0) {
    const startsPart = /(^|,)\s*$/.test(text.slice(0, index));
    const endsPart = /^[\s.]*(,|$)/.test(text.slice(index + target.length));
    if (startsPart && endsPart) return index;
    index = text.indexOf(target, index + 1);
  }
  return -1;
}

// Remove the first whole-part occurrence of `phrase` and the separator that joined it.
export function removePhrase(text, phrase) {
  const target = joinablePhrase(phrase);
  const current = String(text ?? "");
  if (!target) return current;
  const index = wholePartIndex(current, target);
  if (index < 0) return current;
  const before = current.slice(0, index).replace(/[\s,]+$/, "");
  const after = current.slice(index + target.length).replace(/^[\s.]*[\s,]*/, "");
  if (!before) return after;
  if (!after) return before;
  return `${before}, ${after}`;
}

// Swap the first whole-part occurrence of `phrase` for `replacement`; text without one is unchanged.
export function replacePhrase(text, phrase, replacement) {
  const target = joinablePhrase(phrase);
  const current = String(text ?? "");
  const next = joinablePhrase(replacement);
  if (!target || !next) return current;
  const index = wholePartIndex(current, target);
  if (index < 0) return current;
  return `${current.slice(0, index)}${next}${current.slice(index + target.length)}`;
}

export function selectedOptionIds(build, categoryId) {
  return build.selections[categoryId] ?? [];
}

export function isOptionSelected(build, categoryId, optionId) {
  return selectedOptionIds(build, categoryId).includes(optionId);
}

export function isStepEdited(build, stepId) {
  return Object.prototype.hasOwnProperty.call(build.edits, stepId);
}

function selectedOptions(build, category) {
  return selectedOptionIds(build, category.id)
    .map((optionId) => category.options.find((option) => option.id === optionId))
    .filter(Boolean);
}

// The text a step's selections produce in the build's variant: phrases in category order, then
// pick order.
export function derivedStepText(build, catalog, stepId) {
  const step = catalogView(catalog, build.variant).stepById.get(stepId);
  if (!step) return "";
  return joinPhrases(step.categories.flatMap((category) => selectedOptions(build, category).map((option) => option.phrase)));
}

export function stepText(build, catalog, stepId) {
  return isStepEdited(build, stepId) ? build.edits[stepId] : derivedStepText(build, catalog, stepId);
}

export function assemblePrompt(build, catalog) {
  return joinPhrases(catalog.steps.map((step) => stepText(build, catalog, step.id)));
}

export function filledStepCount(build, catalog) {
  return catalog.steps.filter((step) => stepText(build, catalog, step.id).trim()).length;
}

// True while the build holds picks or typed text that leaving would throw away. The variant alone
// is not work.
export function hasUnreturnedWork(build) {
  return Object.values(build.selections).some((ids) => ids.length > 0)
    || Object.values(build.edits).some((text) => String(text).trim());
}

// Pick or unpick an option. An option the build's variant does not offer is ignored.
export function toggleOption(build, catalog, categoryId, optionId) {
  const category = catalogView(catalog, build.variant).categoryById.get(categoryId);
  const option = category?.options.find((item) => item.id === optionId);
  if (!option) return build;
  const current = selectedOptionIds(build, categoryId);
  const wasSelected = current.includes(optionId);
  let next;
  if (wasSelected) next = current.filter((id) => id !== optionId);
  else next = category.selection === "multiple" ? [...current, optionId] : [optionId];

  const selections = { ...build.selections };
  if (next.length) selections[categoryId] = next;
  else delete selections[categoryId];

  let edits = build.edits;
  if (isStepEdited(build, category.stepId)) {
    let text = build.edits[category.stepId];
    for (const removedId of current.filter((id) => !next.includes(id))) {
      const removed = category.options.find((item) => item.id === removedId);
      if (removed) text = removePhrase(text, removed.phrase);
    }
    if (!wasSelected) text = appendPhrase(text, option.phrase);
    edits = { ...build.edits, [category.stepId]: text };
  }
  return { ...build, selections, edits };
}

/**
 * Switch the subject variant (E7). Returns `{ build, dropped }`. Every selection the new variant
 * offers stays; the rest are dropped and listed in `dropped` as
 * `{ stepId, categoryId, categoryTitle, optionId, title }` (catalog titles, catalog order).
 * Steps that are not hand-edited re-derive their text in the new wording. In a hand-edited step, a
 * dropped option's phrase is removed and a kept option's old phrase is swapped for its new one,
 * each only where it stands as a whole comma-separated part. Selections in categories the catalog
 * does not know are kept untouched.
 */
export function switchVariant(build, catalog, variant) {
  if (!isSubjectVariant(variant) || variant === build.variant) return { build, dropped: [] };
  const from = catalogView(catalog, build.variant);
  const to = catalogView(catalog, variant);
  const selections = { ...build.selections };
  const edits = { ...build.edits };
  const dropped = [];
  for (const step of from.steps) {
    const edited = isStepEdited(build, step.id);
    for (const category of step.categories) {
      const ids = selectedOptionIds(build, category.id);
      if (!ids.length) continue;
      const nextOptions = to.categoryById.get(category.id)?.options ?? [];
      const kept = [];
      for (const id of ids) {
        const before = category.options.find((option) => option.id === id);
        const after = nextOptions.find((option) => option.id === id);
        if (after) {
          kept.push(id);
          if (edited && before && before.phrase !== after.phrase) {
            edits[step.id] = replacePhrase(edits[step.id], before.phrase, after.phrase);
          }
          continue;
        }
        // Titles come from the master catalog, so a pick the old view hides is still named.
        dropped.push({ stepId: step.id, categoryId: category.id, categoryTitle: category.title, optionId: id, title: optionTitle(catalog, category.id, id) });
        if (edited && before) edits[step.id] = removePhrase(edits[step.id], before.phrase);
      }
      if (kept.length) selections[category.id] = kept;
      else delete selections[category.id];
    }
  }
  return { build: { ...build, variant, selections, edits }, dropped };
}

export function editStep(build, stepId, text) {
  return { ...build, edits: { ...build.edits, [stepId]: String(text ?? "") } };
}

export function clearStep(build, catalog, stepId) {
  const step = catalog.stepById.get(stepId);
  if (!step) return build;
  const selections = { ...build.selections };
  for (const category of step.categories) delete selections[category.id];
  const edits = { ...build.edits };
  delete edits[stepId];
  return { ...build, selections, edits };
}

// useReducer adapter: `useReducer((state, action) => reducePromptBuild(state, action, catalog), …)`.
export function reducePromptBuild(build, action, catalog) {
  switch (action?.type) {
    case "toggle":
      return toggleOption(build, catalog, action.categoryId, action.optionId);
    case "edit":
      return editStep(build, action.stepId, action.text);
    case "clearStep":
      return clearStep(build, catalog, action.stepId);
    case "setVariant":
      return switchVariant(build, catalog, action.variant).build;
    case "clearAll":
      // Clear all empties the picks and text; the subject variant is a setting, not work, and stays.
      return emptyBuild(build.variant);
    default:
      return build;
  }
}
