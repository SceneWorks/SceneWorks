// Prompt Builder build state (SW-7472/SW-7475/SW-7476, feature SW-F401 E7/E8/E10/E14/E15).
//
// Pure and React-free so later items (Roulette, saved builds, batch) can reuse it.
// A build is plain serializable data:
//
//   { version: 1, variant: "man" | "woman" | "person",
//     selections: { [categoryId]: [optionId, ...] }, edits: { [stepId]: text },
//     roulette: { variantPinned: boolean,
//                 categoryStates: { [categoryId]: "pinned" | "off" },
//                 pinnedOptions: { [categoryId]: [optionId, ...] } } }
//
// `roulette` holds the Roulette pins and states (E14, SW-7476); roulette.js reads them. A category
// missing from `categoryStates` is in the Roll state. `pinnedOptions` only ever names picked
// options: unpicking an option unpins it, and an Off category holds no option pins. A step has no
// pin of its own: pinning a step pins each of its categories, and a step counts as pinned when all
// its categories are pinned or its text is hand-edited (E15). `roulette` was added to version 1
// without a bump, like `variant`: `normalizeBuild` gives a build without it the defaults.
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

// Roulette category states (E14). Roll is the default and is never stored.
export const CATEGORY_ROLL = "roll";
export const CATEGORY_PINNED = "pinned";
export const CATEGORY_OFF = "off";
export const CATEGORY_STATES = Object.freeze([CATEGORY_ROLL, CATEGORY_PINNED, CATEGORY_OFF]);

export function emptyRoulette() {
  return { variantPinned: false, categoryStates: {}, pinnedOptions: {} };
}

export function emptyBuild(variant = DEFAULT_SUBJECT_VARIANT) {
  return {
    version: PROMPT_BUILD_VERSION,
    variant: isSubjectVariant(variant) ? variant : DEFAULT_SUBJECT_VARIANT,
    selections: {},
    edits: {},
    roulette: emptyRoulette(),
  };
}

function isPlainObject(value) {
  return Boolean(value) && typeof value === "object" && !Array.isArray(value);
}

// Why normalizeBuild dropped a stored pick.
export const DROP_UNKNOWN_CATEGORY = "unknown-category";
export const DROP_UNKNOWN_OPTION = "unknown-option";
export const DROP_NOT_IN_VARIANT = "not-in-variant";
export const DROP_SINGLE_SELECT = "single-select";
// Why normalizeBuild dropped a stored Roulette pin or state (SW-7476).
export const DROP_PIN_UNKNOWN_CATEGORY = "pin-unknown-category";
export const DROP_PIN_INVALID = "pin-invalid";
export const DROP_PIN_NOT_PICKED = "pin-not-picked";
export const DROP_PIN_OFF_CATEGORY = "pin-off-category";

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
 * - Roulette pins and states (SW-7476): `variantPinned` is kept when it is a boolean; a category
 *   state is kept for a known category when it is "roll", "pinned" or "off"; an option pin is kept
 *   only for an option the normalized build picked, and never in an Off category. A missing field
 *   (or a build without `roulette`) gets the defaults silently; anything else that is left out is
 *   listed in `dropped` too, with a DROP_PIN_* reason: `{ categoryId, optionId, title, reason }`
 *   where `optionId` is null for a category state, and both ids are null for the variant pin
 *   (title "Subject variant pin") or for unreadable pin data (title "Roulette pins and states",
 *   "Roulette category states" or "Roulette option pins"). Repeated option pins collapse to one
 *   without a report.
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
  build.roulette = normalizeRoulette(raw.roulette, build, catalog, dropped);
  return { build, dropped, unreadable: null };
}

function normalizeRoulette(raw, build, catalog, dropped) {
  const roulette = emptyRoulette();
  const categoryTitle = (categoryId) => catalog.categoryById.get(categoryId)?.title ?? categoryId;
  const dropWhole = (title) => dropped.push({ categoryId: null, optionId: null, title, reason: DROP_PIN_INVALID });
  const dropState = (categoryId, reason) => dropped.push({ categoryId, optionId: null, title: categoryTitle(categoryId), reason });
  const dropPin = (categoryId, optionId, reason) => dropped.push({
    categoryId,
    optionId,
    title: typeof optionId === "string" ? optionTitle(catalog, categoryId, optionId) : String(optionId),
    reason,
  });
  if (raw === undefined || raw === null) return roulette;
  if (!isPlainObject(raw)) {
    dropWhole("Roulette pins and states");
    return roulette;
  }
  if (typeof raw.variantPinned === "boolean") roulette.variantPinned = raw.variantPinned;
  else if (raw.variantPinned !== undefined) dropWhole("Subject variant pin");

  if (raw.categoryStates !== undefined && !isPlainObject(raw.categoryStates)) dropWhole("Roulette category states");
  for (const [categoryId, state] of Object.entries(isPlainObject(raw.categoryStates) ? raw.categoryStates : {})) {
    if (!catalog.categoryById.has(categoryId)) dropState(categoryId, DROP_PIN_UNKNOWN_CATEGORY);
    else if (state === CATEGORY_PINNED || state === CATEGORY_OFF) roulette.categoryStates[categoryId] = state;
    else if (state !== CATEGORY_ROLL) dropState(categoryId, DROP_PIN_INVALID);
  }

  if (raw.pinnedOptions !== undefined && !isPlainObject(raw.pinnedOptions)) dropWhole("Roulette option pins");
  for (const [categoryId, ids] of Object.entries(isPlainObject(raw.pinnedOptions) ? raw.pinnedOptions : {})) {
    if (!Array.isArray(ids)) {
      dropState(categoryId, DROP_PIN_INVALID);
      continue;
    }
    const known = catalog.categoryById.has(categoryId);
    const off = roulette.categoryStates[categoryId] === CATEGORY_OFF;
    const picked = selectedOptionIds(build, categoryId);
    const kept = [];
    for (const id of new Set(ids)) {
      if (typeof id !== "string") dropPin(categoryId, id, DROP_PIN_INVALID);
      else if (!known) dropPin(categoryId, id, DROP_PIN_UNKNOWN_CATEGORY);
      else if (off) dropPin(categoryId, id, DROP_PIN_OFF_CATEGORY);
      else if (!picked.includes(id)) dropPin(categoryId, id, DROP_PIN_NOT_PICKED);
      else kept.push(id);
    }
    if (kept.length) roulette.pinnedOptions[categoryId] = kept;
  }
  return roulette;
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

// Roulette pins and states (E14). Every reader tolerates a build without `roulette`.
export function rouletteOf(build) {
  return build.roulette ?? emptyRoulette();
}

export function categoryState(build, categoryId) {
  return rouletteOf(build).categoryStates[categoryId] ?? CATEGORY_ROLL;
}

export function pinnedOptionIds(build, categoryId) {
  return rouletteOf(build).pinnedOptions[categoryId] ?? [];
}

export function isOptionPinned(build, categoryId, optionId) {
  return pinnedOptionIds(build, categoryId).includes(optionId);
}

export function isVariantPinned(build) {
  return rouletteOf(build).variantPinned === true;
}

// A step counts as pinned when its text is hand-edited (E15) or every one of its categories is.
export function isStepPinned(build, catalog, stepId) {
  if (isStepEdited(build, stepId)) return true;
  const step = catalog.stepById.get(stepId);
  return Boolean(step?.categories.length) && step.categories.every((category) => categoryState(build, category.id) === CATEGORY_PINNED);
}

// Drop option pins whose option is no longer picked, so `pinnedOptions` only names picks.
function withPinsOnPicks(build) {
  const roulette = rouletteOf(build);
  let changed = false;
  const pinnedOptions = {};
  for (const [categoryId, ids] of Object.entries(roulette.pinnedOptions)) {
    const picked = selectedOptionIds(build, categoryId);
    const kept = ids.filter((id) => picked.includes(id));
    if (kept.length !== ids.length) changed = true;
    if (kept.length) pinnedOptions[categoryId] = kept;
  }
  return changed ? { ...build, roulette: { ...roulette, pinnedOptions } } : build;
}

/** Put a category in the Roll, Pinned or Off state. Off also unpins the category's options. */
export function setCategoryState(build, catalog, categoryId, state) {
  if (!catalog.categoryById.has(categoryId) || !CATEGORY_STATES.includes(state)) return build;
  const roulette = rouletteOf(build);
  const categoryStates = { ...roulette.categoryStates };
  if (state === CATEGORY_ROLL) delete categoryStates[categoryId];
  else categoryStates[categoryId] = state;
  const pinnedOptions = { ...roulette.pinnedOptions };
  if (state === CATEGORY_OFF) delete pinnedOptions[categoryId];
  return { ...build, roulette: { ...roulette, categoryStates, pinnedOptions } };
}

/**
 * Pin or unpin a whole step. Pinning puts every category in it in the Pinned state. Unpinning puts
 * its Pinned categories back to Roll (Off ones stay Off) and drops the step's hand edit, because an edited step counts as
 * pinned (E15) and would otherwise stay pinned; the caller confirms before discarding typed text.
 */
export function setStepPinned(build, catalog, stepId, pinned) {
  const step = catalog.stepById.get(stepId);
  if (!step) return build;
  let next = build;
  for (const category of step.categories) {
    // Unpinning returns Pinned categories to Roll; an Off category stays Off.
    if (pinned) next = setCategoryState(next, catalog, category.id, CATEGORY_PINNED);
    else if (categoryState(next, category.id) === CATEGORY_PINNED) next = setCategoryState(next, catalog, category.id, CATEGORY_ROLL);
  }
  if (!pinned && isStepEdited(next, stepId)) {
    const edits = { ...next.edits };
    delete edits[stepId];
    next = { ...next, edits };
  }
  return next;
}

/**
 * Pin or unpin one option. Pinning an option the build has not picked picks it first (an option the
 * variant does not offer is ignored), and an Off category goes back to Roll, since a pin asks
 * Roulette to keep the pick.
 */
export function toggleOptionPin(build, catalog, categoryId, optionId) {
  if (isOptionPinned(build, categoryId, optionId)) {
    const roulette = rouletteOf(build);
    const ids = pinnedOptionIds(build, categoryId).filter((id) => id !== optionId);
    const pinnedOptions = { ...roulette.pinnedOptions };
    if (ids.length) pinnedOptions[categoryId] = ids;
    else delete pinnedOptions[categoryId];
    return { ...build, roulette: { ...roulette, pinnedOptions } };
  }
  let next = isOptionSelected(build, categoryId, optionId) ? build : toggleOption(build, catalog, categoryId, optionId);
  if (!isOptionSelected(next, categoryId, optionId)) return build;
  if (categoryState(next, categoryId) === CATEGORY_OFF) next = setCategoryState(next, catalog, categoryId, CATEGORY_ROLL);
  const roulette = rouletteOf(next);
  const pinnedOptions = { ...roulette.pinnedOptions, [categoryId]: [...pinnedOptionIds(next, categoryId), optionId] };
  return { ...next, roulette: { ...roulette, pinnedOptions } };
}

export function setVariantPinned(build, pinned) {
  return { ...build, roulette: { ...rouletteOf(build), variantPinned: Boolean(pinned) } };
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
  return withPinsOnPicks({ ...build, selections, edits });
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
  return { build: withPinsOnPicks({ ...build, variant, selections, edits }), dropped };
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
  return withPinsOnPicks({ ...build, selections, edits });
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
      // Clear all empties the picks and text. The subject variant, the variant pin and the category
      // states are settings, not work, and stay; option pins go with the picks they pinned.
      return {
        ...emptyBuild(build.variant),
        roulette: { ...rouletteOf(build), categoryStates: { ...rouletteOf(build).categoryStates }, pinnedOptions: {} },
      };
    case "setCategoryState":
      return setCategoryState(build, catalog, action.categoryId, action.state);
    case "setStepPinned":
      return setStepPinned(build, catalog, action.stepId, action.pinned);
    case "toggleOptionPin":
      return toggleOptionPin(build, catalog, action.categoryId, action.optionId);
    case "setVariantPinned":
      return setVariantPinned(build, action.pinned);
    case "replace":
      // A whole build computed outside the reducer: a roll (roulette.js takes a random source, so it
      // must not run inside a reducer) or a history restore.
      return action.build ?? build;
    default:
      return build;
  }
}
