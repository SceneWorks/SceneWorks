// Prompt Builder exclusions (SW-7475, feature SW-F401 E13, used by Roulette for E15).
//
// The catalog declares pairs that exclude each other: two options, or an option and a whole
// category (catalog.js resolves them into `catalog.exclusions`). Picking an excluded combination by
// hand is allowed; the screen shows a warning for every conflict `activeConflicts` reports. Roulette
// checks `candidateConflicts` before it picks an option so a roll never produces one.
//
// A pick is `{ stepId, categoryId, optionId }`. A conflict is `{ exclusion, option, others }`:
// `option` is the pick on the exclusion's option side and `others` the picks on its other side (the
// second option, or every pick in the excluded category).
//
// Pure and React-free; every function takes a build from buildState.js and the resolved catalog.
//
// The checks are indexed (SW-7476): once per resolved catalog (memoized by identity), the exclusions
// are filed by the option and the category they name, and every category and option gets its
// catalog position. `activeConflicts` then costs O(picks + the exclusions those picks name) and
// `candidateConflicts` O(the exclusions naming the candidate or its category), instead of walking
// every option and every exclusion per call. Roulette calls `candidateConflicts` for each random
// pick, so this keeps a roll on the shipped catalog well under a millisecond. Results are the same
// as checking every exclusion against every pick: same conflicts, in declaration order, with
// picks in catalog order.
import { catalogView } from "./catalog.js";

const indexes = new WeakMap();

function push(map, key, value) {
  const list = map.get(key);
  if (list) list.push(value);
  else map.set(key, [value]);
}

// The catalog's exclusion index: `pairsByOption` (option -> option pairs naming it),
// `byOption` (option -> option-and-category exclusions where it is the option), `byCategory`
// (category -> option-and-category exclusions naming it), `order` (exclusion -> declaration
// index), `categoryOrder` and `optionOrder` (id -> catalog position), and `offered` (variant ->
// category -> Set of the option ids that variant offers).
function exclusionIndex(catalog) {
  let index = indexes.get(catalog);
  if (index) return index;
  index = {
    pairsByOption: new Map(),
    byOption: new Map(),
    byCategory: new Map(),
    order: new Map(),
    categoryOrder: new Map(),
    optionOrder: new Map(),
    offered: new Map(),
  };
  (catalog.exclusions ?? []).forEach((exclusion, position) => {
    index.order.set(exclusion, position);
    if (exclusion.type === "options") {
      for (const id of new Set(exclusion.options)) push(index.pairsByOption, id, exclusion);
    } else {
      push(index.byOption, exclusion.option, exclusion);
      push(index.byCategory, exclusion.category, exclusion);
    }
  });
  let categoryPosition = 0;
  for (const step of catalog.steps ?? []) {
    for (const category of step.categories) {
      index.categoryOrder.set(category.id, categoryPosition);
      categoryPosition += 1;
      category.options.forEach((option, position) => index.optionOrder.set(option.id, position));
    }
  }
  indexes.set(catalog, index);
  return index;
}

// The option ids a variant offers in a category, as a Set (built once per catalog and variant).
function offeredIds(catalog, index, variant, categoryId) {
  let byCategory = index.offered.get(variant);
  if (!byCategory) {
    byCategory = new Map();
    for (const category of catalogView(catalog, variant).categoryById.values()) {
      byCategory.set(category.id, new Set(category.options.map((option) => option.id)));
    }
    index.offered.set(variant, byCategory);
  }
  return byCategory.get(categoryId);
}

function byCatalogOrder(index) {
  return (a, b) => (index.categoryOrder.get(a.categoryId) - index.categoryOrder.get(b.categoryId))
    || (index.optionOrder.get(a.optionId) - index.optionOrder.get(b.optionId));
}

// The build's picks that its subject variant offers, in catalog order.
function picksOf(build, catalog, index) {
  const view = catalogView(catalog, build.variant);
  const picks = [];
  for (const [categoryId, ids] of Object.entries(build.selections ?? {})) {
    const category = view.categoryById.get(categoryId);
    const offered = category && offeredIds(catalog, index, build.variant, categoryId);
    if (!offered || !Array.isArray(ids)) continue;
    for (const optionId of new Set(ids)) {
      if (offered.has(optionId)) picks.push({ stepId: category.stepId, categoryId, optionId });
    }
  }
  return picks.sort(byCatalogOrder(index));
}

// The conflicts `picks` break among `exclusions` (already in declaration order).
function conflictsAmong(picks, exclusions) {
  const byOption = new Map(picks.map((pick) => [pick.optionId, pick]));
  const conflicts = [];
  for (const exclusion of exclusions) {
    if (exclusion.type === "options") {
      const [first, second] = exclusion.options.map((id) => byOption.get(id));
      if (first && second) conflicts.push({ exclusion, option: first, others: [second] });
      continue;
    }
    const option = byOption.get(exclusion.option);
    const others = option ? picks.filter((pick) => pick.categoryId === exclusion.category) : [];
    if (others.length) conflicts.push({ exclusion, option, others });
  }
  return conflicts;
}

// The exclusions that `optionIds` (and, with `categoryId`, that category) are named in, once
// each, in declaration order.
function exclusionsNaming(index, optionIds, categoryId) {
  const found = new Set();
  for (const id of optionIds) {
    for (const exclusion of index.pairsByOption.get(id) ?? []) found.add(exclusion);
    for (const exclusion of index.byOption.get(id) ?? []) found.add(exclusion);
  }
  if (categoryId !== undefined) for (const exclusion of index.byCategory.get(categoryId) ?? []) found.add(exclusion);
  return [...found].sort((a, b) => index.order.get(a) - index.order.get(b));
}

/** Every exclusion the build's current picks break, in declaration order. */
export function activeConflicts(build, catalog) {
  const index = exclusionIndex(catalog);
  const picks = picksOf(build, catalog, index);
  return conflictsAmong(picks, exclusionsNaming(index, picks.map((pick) => pick.optionId)));
}

/**
 * The conflicts picking `optionId` in `categoryId` would cause with the build's other picks. In a
 * single-select category the candidate replaces the current pick, so that pick does not count.
 * Empty when the candidate is safe to pick (or is not offered by the build's variant).
 */
export function candidateConflicts(build, catalog, categoryId, optionId) {
  const index = exclusionIndex(catalog);
  const category = catalogView(catalog, build.variant).categoryById.get(categoryId);
  if (!category || !offeredIds(catalog, index, build.variant, categoryId)?.has(optionId)) return [];
  const exclusions = exclusionsNaming(index, [optionId], categoryId);
  if (!exclusions.length) return [];
  const candidate = { stepId: category.stepId, categoryId, optionId };
  // A pick counts when the build holds it, its variant offers it, and the candidate does not
  // replace it (a single-select category's current pick, or the candidate itself).
  const counts = (pickCategoryId, pickOptionId) =>
    (pickCategoryId !== categoryId || (category.selection === "multiple" && pickOptionId !== optionId))
    && Boolean(build.selections?.[pickCategoryId]?.includes(pickOptionId))
    && Boolean(offeredIds(catalog, index, build.variant, pickCategoryId)?.has(pickOptionId));
  const pickOf = (pickOptionId) => {
    if (pickOptionId === optionId) return candidate;
    const pickCategoryId = catalog.categoryIdByOption.get(pickOptionId);
    return pickCategoryId && counts(pickCategoryId, pickOptionId)
      ? { stepId: catalog.categoryById.get(pickCategoryId).stepId, categoryId: pickCategoryId, optionId: pickOptionId }
      : null;
  };
  const picksIn = (pickCategoryId) => [...new Set(build.selections?.[pickCategoryId] ?? [])]
    .filter((id) => counts(pickCategoryId, id))
    .sort((a, b) => index.optionOrder.get(a) - index.optionOrder.get(b))
    .map((id) => ({ stepId: catalog.categoryById.get(pickCategoryId).stepId, categoryId: pickCategoryId, optionId: id }));
  // Only the exclusions naming the candidate or its category can involve it, so each is checked
  // directly against the picks it names, as in `conflictsAmong`.
  const conflicts = [];
  for (const exclusion of exclusions) {
    if (exclusion.type === "options") {
      const [first, second] = exclusion.options.map(pickOf);
      if (first && second) conflicts.push({ exclusion, option: first, others: [second] });
    } else if (exclusion.option === optionId) {
      const others = picksIn(exclusion.category);
      if (others.length) conflicts.push({ exclusion, option: candidate, others });
    } else {
      const option = pickOf(exclusion.option);
      if (option) conflicts.push({ exclusion, option, others: [...picksIn(categoryId), candidate] });
    }
  }
  return conflicts;
}

/**
 * The exclusions that involve an option, whichever side it is on: pairs naming it, pairs naming
 * its category, and option-to-category pairs where it is the option. Static: ignores the build.
 */
export function exclusionsFor(catalog, categoryId, optionId) {
  return (catalog.exclusions ?? []).filter((exclusion) =>
    exclusion.type === "options"
      ? exclusion.options.includes(optionId)
      : exclusion.option === optionId || exclusion.category === categoryId,
  );
}

function pickTitle(view, pick) {
  const option = view.categoryById.get(pick.categoryId)?.options.find((item) => item.id === pick.optionId);
  return `"${option?.title ?? pick.optionId}"`;
}

/** One sentence naming both sides of a conflict, in the variant's titles. */
export function describeConflict(conflict, catalog, variant) {
  const view = catalogView(catalog, variant);
  const first = pickTitle(view, conflict.option);
  if (conflict.exclusion.type === "options") {
    return `${first} and ${pickTitle(view, conflict.others[0])} exclude each other.`;
  }
  const categoryTitle = view.categoryById.get(conflict.exclusion.category)?.title ?? conflict.exclusion.category;
  const others = conflict.others.map((pick) => pickTitle(view, pick)).join(", ");
  return `${first} and ${categoryTitle} ${others} exclude each other.`;
}
