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
// A step may declare `rollAs: "one"` (SW-7480; Style, whose eight groups would otherwise stack
// eight styles). In such a step a roll fills exactly one Roll category, chosen at random, with one
// pick, and leaves its other Roll categories empty; when the step already holds a kept pick (a
// pinned option, a pick in a Pinned category, or an edited step) the roll adds nothing there.
// Without `rollAs`, or with "each", every Roll category rolls as above.
//
// Every random pick is an option the build's variant offers and that `candidateConflicts` clears
// against every pick placed so far, kept picks included, so a roll never adds an excluded
// combination (E13/E15). A Roll category with no option left that fits stays empty and is reported
// in `unfilled`. Pinned and edited picks are placed before any random pick, so earlier categories
// avoid conflicts with later pins.
//
// The subject variant is kept when it is pinned, and when a Subject, Pose or Clothing step is
// hand-edited (its typed text was written for that variant). Otherwise the roll picks uniformly
// among the variants that keep every kept pick as it is: each kept pick must exist in the variant
// with the same wording (phrase, tag and negative), so a pinned step's text never changes (E14).
// The current variant always qualifies.
//
// Roll history (E16) holds only rolled selections: `{ variant, selections }` snapshots. Restoring
// one keeps the current pins, states and hand edits: kept categories keep their current picks, Off
// categories stay empty, and a restored pick that the kept picks exclude is left out and reported.
import {
  CATEGORY_OFF,
  CATEGORY_PINNED,
  categoryState,
  isStepEdited,
  isVariantPinned,
  pinnedOptionIds,
  selectedOptionIds,
} from "./buildState.js";
import { availableOptions, SUBJECT_VARIANTS, VARIANT_STEP_IDS } from "./catalog.js";
import { candidateConflicts } from "./exclusions.js";

// The roll maximum of a multi-select category when the catalog declares none, and of every
// single-select category (which always gets exactly one pick when rolled).
export const DEFAULT_MULTI_ROLL_MAX = 2;
export const DEFAULT_SINGLE_ROLL_MAX = 1;

// Step roll modes (SW-7480 declares `rollAs` on a step; "each" when absent).
export const ROLL_EACH = "each";
export const ROLL_ONE = "one";

// How many random candidates a pick tries before it falls back to scanning every candidate.
// Measured 2026-12-09 in Vitest/jsdom on the shipped 692-option, 336-exclusion catalog, rolling
// from an empty Person build: about 0.08 ms per roll with sampling and the indexed exclusion checks
// in exclusions.js, against 0.84 ms with sampling and the unindexed checks.
const PICK_ATTEMPTS = 8;

/**
 * The most picks Roulette gives a category: the catalog's `rollMax` (SW-7480) when it is a
 * non-negative integer, otherwise 1 for a single-select and 2 for a multi-select category. Reads
 * the master category (`catalog.categoryById`), which is where the resolver keeps catalog fields.
 */
export function rollMaxOf(category) {
  if (category?.selection !== "multiple") return DEFAULT_SINGLE_ROLL_MAX;
  return Number.isInteger(category.rollMax) && category.rollMax >= 0 ? category.rollMax : DEFAULT_MULTI_ROLL_MAX;
}

/** A step's roll mode: "one" when the catalog step declares `rollAs: "one"`, otherwise "each". */
export function rollAsOf(step) {
  return step?.rollAs === ROLL_ONE ? ROLL_ONE : ROLL_EACH;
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
 * Whether switching to `variant` keeps every kept pick as it is. A hand-edited Subject, Pose or
 * Clothing step holds the variant outright, picks or not: its text was typed for that variant.
 * Otherwise each pick in a kept category and each pinned option must exist in `variant` with the
 * same wording.
 */
export function variantKeepsPicks(build, catalog, variant) {
  if (variant === build.variant) return true;
  if (VARIANT_STEP_IDS.some((stepId) => catalog.stepById.has(stepId) && isStepEdited(build, stepId))) return false;
  for (const category of catalog.categoryById.values()) {
    const ids = isCategoryKept(build, category) ? selectedOptionIds(build, category.id) : pinnedOptionIds(build, category.id);
    if (!ids.length) continue;
    const from = availableOptions(catalog, build.variant, category.id);
    const to = availableOptions(catalog, variant, category.id);
    for (const id of ids) {
      const after = to.find((option) => option.id === id);
      const before = from.find((option) => option.id === id);
      if (!after || (before && !sameWording(before, after))) return false;
    }
  }
  return true;
}

/** The variants a roll may pick: only the current one when the variant is pinned. */
export function rollableVariants(build, catalog) {
  if (isVariantPinned(build)) return [build.variant];
  return SUBJECT_VARIANTS.filter((variant) => variantKeepsPicks(build, catalog, variant));
}

// The picks Roulette keeps: kept categories as they are and pinned options in Roll categories;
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
 * Add one random pick to `category` in `working` (whose `selections` it mutates; the caller owns
 * that object). Tries up to PICK_ATTEMPTS random candidates and keeps the first that
 * `candidateConflicts` clears; only when all of them conflict does it scan every candidate. Both
 * paths pick uniformly among the candidates that fit. Returns whether a pick was placed.
 */
function addRandomPick(working, catalog, category, offered, rng) {
  const picked = working.selections[category.id] ?? [];
  const pool = offered.filter((option) => !picked.includes(option.id));
  if (!pool.length) return false;
  const fits = (option) => !candidateConflicts(working, catalog, category.id, option.id).length;
  let choice = null;
  for (let attempt = 0; attempt < PICK_ATTEMPTS && !choice; attempt += 1) {
    const candidate = pool[randomIndex(rng, pool.length)];
    if (fits(candidate)) choice = candidate;
  }
  if (!choice) {
    const candidates = pool.filter(fits);
    if (!candidates.length) return false;
    choice = candidates[randomIndex(rng, candidates.length)];
  }
  working.selections[category.id] = [...picked, choice.id];
  return true;
}

// Fisher-Yates over a copy, driven by `rng`.
function shuffled(items, rng) {
  const copy = [...items];
  for (let index = copy.length - 1; index > 0; index -= 1) {
    const other = randomIndex(rng, index + 1);
    [copy[index], copy[other]] = [copy[other], copy[index]];
  }
  return copy;
}

function isRollCategory(build, category) {
  return !isCategoryKept(build, category) && categoryState(build, category.id) !== CATEGORY_OFF;
}

/**
 * Roll the build (E14/E15). `rng` is a function returning floats in [0, 1) (`Math.random` or
 * `createRng(seed)`). Returns `{ build, rolledPicks, unfilled }`: `rolledPicks` counts the random
 * picks the roll placed (kept and pinned picks do not count); `unfilled` lists, in catalog order,
 * `{ stepId, categoryId, categoryTitle }` for every Roll category that wanted a pick but had no
 * option left that the variant offers without an excluded combination (a category the variant does
 * not offer at all is not listed). A `rollAs: "one"` step that could place nothing is listed once as
 * `{ stepId, categoryId: null, categoryTitle: <step title> }`. Pins, states and edits come back
 * unchanged.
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
    const rollCategories = step.categories.filter((category) => isRollCategory(build, category));
    if (!rollCategories.length) continue;
    if (rollAsOf(step) === ROLL_ONE) {
      if (step.categories.some((category) => selections[category.id]?.length)) continue;
      let placed = false;
      for (const category of shuffled(rollCategories, rng)) {
        placed = addRandomPick(working, catalog, category, availableOptions(catalog, variant, category.id), rng);
        if (placed) break;
      }
      if (placed) rolledPicks += 1;
      else if (rollCategories.some((category) => availableOptions(catalog, variant, category.id).length)) {
        unfilled.push({ stepId: step.id, categoryId: null, categoryTitle: step.title });
      }
      continue;
    }
    for (const category of rollCategories) {
      const offered = availableOptions(catalog, variant, category.id);
      const current = selections[category.id] ?? [];
      const wanted = category.selection === "multiple"
        ? Math.max(randomIndex(rng, rollMaxOf(category) + 1) - current.length, 0)
        : current.length ? 0 : 1;
      let placed = 0;
      while (placed < wanted && addRandomPick(working, catalog, category, offered, rng)) placed += 1;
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
 * Restore a history snapshot into the current build (E16). Returns `{ build, dropped }`. Pins,
 * states and hand edits stay as they are now: kept categories (Pinned, or in an edited step) keep
 * their current picks, pinned options stay picked, and Off categories stay empty. Every other
 * category takes the snapshot's picks that the restored variant offers, except a pick that
 * `candidateConflicts` flags against the kept picks; those are left out and listed in `dropped` as
 * `{ categoryId, categoryTitle, optionId, title }`. The snapshot's variant is used unless the
 * variant is pinned or would not keep the current kept picks.
 */
export function restoreSnapshot(build, catalog, snapshot) {
  const variant = !isVariantPinned(build) && SUBJECT_VARIANTS.includes(snapshot.variant) && variantKeepsPicks(build, catalog, snapshot.variant)
    ? snapshot.variant
    : build.variant;
  const kept = { ...build, variant, selections: keptSelections(build, catalog) };
  const selections = { ...kept.selections };
  const dropped = [];
  for (const category of catalog.categoryById.values()) {
    if (!isRollCategory(build, category)) continue;
    const offered = availableOptions(catalog, variant, category.id);
    const pinned = pinnedOptionIds(build, category.id);
    if (pinned.length && category.selection !== "multiple") continue;
    const ids = [];
    for (const id of snapshot.selections[category.id] ?? []) {
      const option = offered.find((item) => item.id === id);
      if (!option || pinned.includes(id)) continue;
      if (candidateConflicts(kept, catalog, category.id, id).length) {
        dropped.push({ categoryId: category.id, categoryTitle: category.title, optionId: id, title: option.title });
      } else {
        ids.push(id);
      }
    }
    if (category.selection !== "multiple") ids.splice(1);
    const next = [...ids, ...pinned];
    if (next.length) selections[category.id] = next;
    else delete selections[category.id];
  }
  return { build: { ...build, variant, selections }, dropped };
}

/**
 * Roll history: `{ entries, index, shown }`. Each entry is a snapshot plus `roll`, the roll's
 * number, or null for picks the user made by hand (before a roll, or after Back or Forward).
 * `shown` is the snapshot of the build as the last roll or restore left it, so hand picks made
 * since then can be told apart from a restore that had to leave picks out.
 */
export function emptyRollHistory() {
  return { entries: [], index: -1, shown: null };
}

// When the build no longer matches what the last roll or restore showed, record its picks as a
// hand-picks entry right after the current one, so moving or rolling never loses them.
function withHandPicks(history, build) {
  const current = rollSnapshot(build);
  const shown = history.shown ?? history.entries[history.index] ?? null;
  if (history.index < 0 || sameSnapshot(shown, current)) return history;
  const entries = [...history.entries];
  entries.splice(history.index + 1, 0, { ...current, roll: null });
  return { ...history, entries, index: history.index + 1, shown: current };
}

/**
 * Record a roll. Hand picks made since the last roll or restore (or, on the first roll, the picks
 * the build started with) are recorded first, so Back returns to them. Entries after that are
 * dropped and the roll is appended.
 */
export function recordRoll(history, before, rolled) {
  const base = history.index < 0
    ? { entries: [{ ...rollSnapshot(before), roll: null }], index: 0, shown: rollSnapshot(before) }
    : withHandPicks(history, before);
  const entries = base.entries.slice(0, base.index + 1);
  const roll = Math.max(0, ...entries.map((entry) => entry.roll ?? 0)) + 1;
  entries.push({ ...rollSnapshot(rolled), roll });
  return { entries, index: entries.length - 1, shown: rollSnapshot(rolled) };
}

/**
 * Whether Back can move. With `build`, hand picks made since the last roll or restore count: Back
 * then returns to the entry they were made on, even from the first entry.
 */
export function canGoBack(history, build) {
  if (history.index > 0) return true;
  return Boolean(build) && withHandPicks(history, build) !== history;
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

/**
 * Back (-1) or Forward (+1) from the current build. Hand picks made since the last roll or restore
 * are recorded first (as an entry after the current one), then the target entry is restored.
 * Returns `{ history, build, dropped }`, or null when there is nowhere to move.
 */
export function navigateHistory(history, build, catalog, step) {
  const recorded = withHandPicks(history, build);
  const moved = moveInHistory(recorded, step);
  if (moved === recorded) return null;
  const restored = restoreSnapshot(build, catalog, moved.entries[moved.index]);
  return { history: { ...moved, shown: rollSnapshot(restored.build) }, build: restored.build, dropped: restored.dropped };
}

/** `{ roll, rolls }`: the current entry's roll number (null for hand picks) and the total. */
export function historyPosition(history) {
  const rolls = history.entries.filter((entry) => entry.roll !== null).length;
  return { roll: history.entries[history.index]?.roll ?? null, rolls };
}
