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
import { catalogView } from "./catalog.js";

// The build's picks that its subject variant offers, in catalog order.
function picksOf(build, catalog) {
  const view = catalogView(catalog, build.variant);
  const picks = [];
  for (const step of view.steps) {
    for (const category of step.categories) {
      const ids = build.selections?.[category.id] ?? [];
      for (const option of category.options) {
        if (ids.includes(option.id)) picks.push({ stepId: step.id, categoryId: category.id, optionId: option.id });
      }
    }
  }
  return picks;
}

function conflictsAmong(picks, catalog) {
  const byOption = new Map(picks.map((pick) => [pick.optionId, pick]));
  const conflicts = [];
  for (const exclusion of catalog.exclusions ?? []) {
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

/** Every exclusion the build's current picks break, in declaration order. */
export function activeConflicts(build, catalog) {
  return conflictsAmong(picksOf(build, catalog), catalog);
}

/**
 * The conflicts picking `optionId` in `categoryId` would cause with the build's other picks. In a
 * single-select category the candidate replaces the current pick, so that pick does not count.
 * Empty when the candidate is safe to pick (or is not offered by the build's variant).
 */
export function candidateConflicts(build, catalog, categoryId, optionId) {
  const view = catalogView(catalog, build.variant);
  const category = view.categoryById.get(categoryId);
  if (!category?.options.some((option) => option.id === optionId)) return [];
  const candidate = { stepId: category.stepId, categoryId, optionId };
  const others = picksOf(build, catalog).filter(
    (pick) => pick.categoryId !== categoryId || (category.selection === "multiple" && pick.optionId !== optionId),
  );
  return conflictsAmong([...others, candidate], catalog).filter(
    (conflict) => conflict.option === candidate || conflict.others.includes(candidate),
  );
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
