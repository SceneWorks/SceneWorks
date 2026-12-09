// Prompt Builder Roulette (SW-7476, feature SW-F401 E14/E15/E16).
//
// `rollBuild(build, catalog, rng)` is a pure function of its inputs: the same build, catalog and
// random source give the same result, and nothing is mutated. Batch Roulette (SW-7478) calls it N
// times with one random source to get N rolls under the same pins and states.
//
// What a roll does, category by category (in catalog order):
//
// - a category in a hand-edited step, or in the Pinned state, keeps its picks (E15: an edited step
//   counts as pinned, and its text is never touched);
// - an Off category is left empty;
// - a Roll category keeps its pinned options and gets random picks: a single-select category one
//   pick (unless an option in it is pinned), a multi-select category a random count from zero to
//   its roll maximum, counting the pinned options.
//
// Every random pick is an option the build's variant offers and that `candidateConflicts` clears
// against every pick placed so far, kept picks included, so a roll never adds an excluded
// combination (E13/E15). A Roll category with no option left that fits stays empty and is reported
// in `unfilled`. Pinned and edited picks are placed before any random pick, so earlier categories
// avoid conflicts with later pins.
//
// The subject variant is kept when it is pinned. Otherwise the roll picks uniformly among the
// variants that keep every kept pick as it is: each kept pick must exist in the variant, and a
// pinned pick outside an edited step must keep the same wording (phrase, tag and negative), so a
// pinned step's text never changes (E14). The current variant always qualifies.
//
// Roll history (E16) holds only rolled selections: `{ variant, selections }` snapshots. Restoring
// one keeps the current pins, states and hand edits, and lays the current kept picks over it.
import {
  CATEGORY_OFF,
  CATEGORY_PINNED,
  categoryState,
  isStepEdited,
  isVariantPinned,
  pinnedOptionIds,
  selectedOptionIds,
} from "./buildState.js";
import { availableOptions, SUBJECT_VARIANTS } from "./catalog.js";
import { candidateConflicts } from "./exclusions.js";

// The roll maximum of a multi-select category when the catalog declares none, and of every
// single-select category (which always gets exactly one pick when rolled).
export const DEFAULT_MULTI_ROLL_MAX = 2;
export const DEFAULT_SINGLE_ROLL_MAX = 1;

/**
 * The most picks Roulette gives a category: the catalog's `rollMax` (SW-7480) when it is a
 * non-negative integer, otherwise 1 for a single-select and 2 for a multi-select category. Reads
 * the master category (`catalog.categoryById`), which is where the resolver keeps catalog fields.
 */
export function rollMaxOf(category) {
  if (category?.selection !== "multiple") return DEFAULT_SINGLE_ROLL_MAX;
  return Number.isInteger(category.rollMax) && category.rollMax >= 0 ? category.rollMax : DEFAULT_MULTI_ROLL_MAX;
}

/**
 * A seedable random source: `createRng(seed)` returns a function that, like `Math.random`, gives
 * a float in [0, 1) on each call. The same seed gives the same sequence (mulberry32). A string
 * seed is hashed; any other seed is read as a 32-bit unsigned integer.
 */
export function createRng(seed) {
  let state = typeof seed === "string" ? hashSeed(seed) : Number(seed) >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function hashSeed(text) {
  let hash = 2166136261;
  for (let index = 0; index < text.length; index += 1) {
    hash = Math.imul(hash ^ text.charCodeAt(index), 16777619);
  }
  return hash >>> 0;
}

/** A fresh 32-bit seed for `createRng`, from the platform's crypto source when there is one. */
export function randomSeed() {
  const crypto = globalThis.crypto;
  if (crypto?.getRandomValues) return crypto.getRandomValues(new Uint32Array(1))[0];
  return Math.floor(Math.random() * 4294967296) >>> 0;
}

// An integer in [0, count) from a [0, 1) source; a source that misbehaves still stays in range.
function randomIndex(rng, count) {
  const value = Number(rng());
  const index = Math.floor((Number.isFinite(value) ? value : 0) * count);
  return Math.min(Math.max(index, 0), count - 1);
}

// Whether Roulette must keep this category's picks as they are.
function isCategoryKept(build, category) {
  return isStepEdited(build, category.stepId) || categoryState(build, category.id) === CATEGORY_PINNED;
}

function sameWording(a, b) {
  return a.phrase === b.phrase && a.tag === b.tag && a.negative === b.negative;
}

/**
 * Whether switching to `variant` keeps every kept pick as it is: each pick in a kept category and
 * each pinned option exists in `variant`, and a pinned pick outside an edited step keeps its exact
 * wording there.
 */
export function variantKeepsPicks(build, catalog, variant) {
  if (variant === build.variant) return true;
  for (const category of catalog.categoryById.values()) {
    const edited = isStepEdited(build, category.stepId);
    const ids = isCategoryKept(build, category) ? selectedOptionIds(build, category.id) : pinnedOptionIds(build, category.id);
    if (!ids.length) continue;
    const from = availableOptions(catalog, build.variant, category.id);
    const to = availableOptions(catalog, variant, category.id);
    for (const id of ids) {
      const after = to.find((option) => option.id === id);
      if (!after) return false;
      const before = from.find((option) => option.id === id);
      if (!edited && before && !sameWording(before, after)) return false;
    }
  }
  return true;
}

/** The variants a roll may pick: only the current one when the variant is pinned. */
export function rollableVariants(build, catalog) {
  if (isVariantPinned(build)) return [build.variant];
  return SUBJECT_VARIANTS.filter((variant) => variantKeepsPicks(build, catalog, variant));
}

// The picks a roll starts from: kept categories as they are, pinned options in Roll categories,
// everything else in the catalog empty. Selections in categories the catalog does not know stay.
function keptSelections(build, catalog) {
  const selections = { ...build.selections };
  for (const category of catalog.categoryById.values()) {
    delete selections[category.id];
    if (isCategoryKept(build, category)) {
      const ids = selectedOptionIds(build, category.id);
      if (ids.length) selections[category.id] = [...ids];
    } else if (categoryState(build, category.id) !== CATEGORY_OFF) {
      const pinned = pinnedOptionIds(build, category.id);
      if (pinned.length) selections[category.id] = [...pinned];
    }
  }
  return selections;
}

/**
 * Roll the build (E14/E15). `rng` is a function returning floats in [0, 1) (`Math.random` or
 * `createRng(seed)`). Returns `{ build, rolledPicks, unfilled }`: `rolledPicks` counts the random
 * picks the roll placed (kept and pinned picks do not count); `unfilled` lists, in catalog order,
 * `{ stepId, categoryId, categoryTitle }` for every Roll category that wanted a pick but had no
 * option left that the variant offers without an excluded combination. A category the variant does
 * not offer at all is not listed. Pins, states and edits come back unchanged.
 */
export function rollBuildDetailed(build, catalog, rng = Math.random) {
  const variants = rollableVariants(build, catalog);
  const variant = variants.length > 1 ? variants[randomIndex(rng, variants.length)] : build.variant;
  const selections = keptSelections(build, catalog);
  // `working` shares `selections`, so each conflict check sees every pick placed so far.
  const working = { ...build, variant, selections };
  let rolledPicks = 0;
  const unfilled = [];
  for (const step of catalog.steps) {
    for (const category of step.categories) {
      if (isCategoryKept(build, category) || categoryState(build, category.id) === CATEGORY_OFF) continue;
      const offered = availableOptions(catalog, variant, category.id);
      const current = selections[category.id] ?? [];
      const multiple = category.selection === "multiple";
      const wanted = multiple
        ? Math.max(randomIndex(rng, rollMaxOf(category) + 1) - current.length, 0)
        : current.length ? 0 : 1;
      let placed = 0;
      while (placed < wanted) {
        const picked = selections[category.id] ?? [];
        const candidates = offered.filter(
          (option) => !picked.includes(option.id) && !candidateConflicts(working, catalog, category.id, option.id).length,
        );
        if (!candidates.length) break;
        selections[category.id] = [...picked, candidates[randomIndex(rng, candidates.length)].id];
        placed += 1;
      }
      rolledPicks += placed;
      if (wanted > 0 && offered.length && !(selections[category.id]?.length)) {
        unfilled.push({ stepId: step.id, categoryId: category.id, categoryTitle: category.title });
      }
    }
  }
  return { build: { ...build, variant, selections }, rolledPicks, unfilled };
}

/** `rollBuildDetailed(...).build`: the rolled build alone. */
export function rollBuild(build, catalog, rng = Math.random) {
  return rollBuildDetailed(build, catalog, rng).build;
}

// --- Roll history (E16) -------------------------------------------------------------------------

/** The part of a build that roll history records: the variant and the picks. */
export function rollSnapshot(build) {
  return { variant: build.variant, selections: build.selections };
}

function sameIds(a = [], b = []) {
  return a.length === b.length && a.every((id, index) => id === b[index]);
}

export function sameSnapshot(a, b) {
  if (!a || !b || a.variant !== b.variant) return false;
  const keys = new Set([...Object.keys(a.selections), ...Object.keys(b.selections)]);
  return [...keys].every((key) => sameIds(a.selections[key], b.selections[key]));
}

/**
 * Restore a history snapshot into the current build (E16). Pins, states and hand edits stay as
 * they are now. Kept categories (pinned or in an edited step) keep their current picks, and pinned
 * options stay picked; every other category takes the snapshot's picks that the restored variant
 * offers. The snapshot's variant is used unless the variant is pinned or would not keep the
 * current kept picks.
 */
export function restoreSnapshot(build, catalog, snapshot) {
  const variant = !isVariantPinned(build) && SUBJECT_VARIANTS.includes(snapshot.variant) && variantKeepsPicks(build, catalog, snapshot.variant)
    ? snapshot.variant
    : build.variant;
  const selections = { ...build.selections };
  for (const category of catalog.categoryById.values()) {
    if (isCategoryKept(build, category)) continue;
    const offered = availableOptions(catalog, variant, category.id);
    const pinned = pinnedOptionIds(build, category.id);
    let ids = (snapshot.selections[category.id] ?? []).filter((id) => offered.some((option) => option.id === id));
    if (pinned.length) {
      ids = category.selection === "multiple" ? [...ids.filter((id) => !pinned.includes(id)), ...pinned] : [pinned[0]];
    }
    if (ids.length) selections[category.id] = ids;
    else delete selections[category.id];
  }
  return { ...build, variant, selections };
}

/**
 * Roll history: `{ entries, index }`. Each entry is a snapshot plus `roll`, the roll's number, or
 * null for the picks the user had before a roll (so Back from a roll returns to them).
 */
export function emptyRollHistory() {
  return { entries: [], index: -1 };
}

/**
 * Record a roll. Entries after the current one are dropped. When the build before the roll differs
 * from the current entry (the first roll, or hand picks since the last roll or restore), it is
 * recorded first, so Back returns to it.
 */
export function recordRoll(history, before, rolled) {
  const entries = history.entries.slice(0, history.index + 1);
  const previous = rollSnapshot(before);
  if (!sameSnapshot(entries[entries.length - 1], previous)) entries.push({ ...previous, roll: null });
  const roll = Math.max(0, ...entries.map((entry) => entry.roll ?? 0)) + 1;
  entries.push({ ...rollSnapshot(rolled), roll });
  return { entries, index: entries.length - 1 };
}

export function canGoBack(history) {
  return history.index > 0;
}

export function canGoForward(history) {
  return history.index >= 0 && history.index < history.entries.length - 1;
}

/** Move `step` entries (-1 back, +1 forward); returns the history unchanged when it cannot. */
export function moveInHistory(history, step) {
  const index = history.index + step;
  if (index < 0 || index >= history.entries.length || history.index < 0) return history;
  return { ...history, index };
}

/** `{ roll, rolls }`: the current entry's roll number (null before the first roll) and the total. */
export function historyPosition(history) {
  const rolls = history.entries.filter((entry) => entry.roll !== null).length;
  return { roll: history.entries[history.index]?.roll ?? null, rolls };
}
