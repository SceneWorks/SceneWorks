// Prompt Builder build state (SW-7472, feature SW-F401 E8/E10).
//
// Pure and React-free so later items (variants, Roulette, saved builds, batch) can reuse it.
// A build is plain serializable data:
//
//   { version: 1, selections: { [categoryId]: [optionId, ...] }, edits: { [stepId]: text } }
//
// `selections` keeps pick order within a category and has no empty arrays. A step listed in
// `edits` is hand-edited: its text belongs to the user. Picking an option in an edited step adds
// that option's phrase to the user's text; unpicking removes the phrase when it still appears
// verbatim. Every other step derives its text from its selections. Clearing a step drops both its
// selections and its edit.
//
// Every function takes the resolved catalog from catalog.js; none mutates its input.

export const PROMPT_BUILD_VERSION = 1;

export function emptyBuild() {
  return { version: PROMPT_BUILD_VERSION, selections: {}, edits: {} };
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

// Remove the first occurrence of `phrase` that stands as a whole comma-separated part (start or a
// comma before it, end or a comma after it, case as stored) and the separator that joined it. A
// match inside a longer word or a longer part of hand-typed text is left alone. Phrases may
// themselves contain commas, so this matches on boundaries rather than splitting on commas.
export function removePhrase(text, phrase) {
  const target = joinablePhrase(phrase);
  const current = String(text ?? "");
  if (!target) return current;
  let index = current.indexOf(target);
  while (index >= 0) {
    const startsPart = /(^|,)\s*$/.test(current.slice(0, index));
    const endsPart = /^[\s.]*(,|$)/.test(current.slice(index + target.length));
    if (startsPart && endsPart) break;
    index = current.indexOf(target, index + 1);
  }
  if (index < 0) return current;
  const before = current.slice(0, index).replace(/[\s,]+$/, "");
  const after = current.slice(index + target.length).replace(/^[\s.]*[\s,]*/, "");
  if (!before) return after;
  if (!after) return before;
  return `${before}, ${after}`;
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

// The text a step's selections produce: phrases in category order, then pick order.
export function derivedStepText(build, catalog, stepId) {
  const step = catalog.stepById.get(stepId);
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

// True while the build holds picks or typed text that leaving would throw away.
export function hasUnreturnedWork(build) {
  return Object.values(build.selections).some((ids) => ids.length > 0)
    || Object.values(build.edits).some((text) => String(text).trim());
}

export function toggleOption(build, catalog, categoryId, optionId) {
  const category = catalog.categoryById.get(categoryId);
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
    case "clearAll":
      return emptyBuild();
    default:
      return build;
  }
}
