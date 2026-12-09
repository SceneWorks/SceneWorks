// Prompt Builder search (SW-7475, feature SW-F401 E12). Filters options across all six steps by
// title, phrase and display group (SW-7480: "formal", "swimwear", "indoor"), in the wording of the
// build's subject variant. Every whitespace-separated term must appear (case-insensitive) in that
// text. Pure and React-free; it scans the
// lowercased index catalog.js precomputes for each variant view.
import { catalogView } from "./catalog.js";

// How many matching tiles the screen renders at most; the rest wait for a narrower query.
export const SEARCH_RESULT_LIMIT = 60;

export function searchTerms(query) {
  return String(query ?? "").toLowerCase().split(/\s+/).filter(Boolean);
}

/**
 * The options matching `query` in `variant`: `{ groups, total }`. `total` counts every match;
 * `groups` holds the first `limit` matches in catalog order, grouped by step and then category as
 * `[{ step, categories: [{ category, options }] }]`. Steps and categories without a shown match are
 * left out; an empty query matches nothing.
 */
export function searchCatalog(catalog, variant, query, limit = Infinity) {
  const terms = searchTerms(query);
  if (!terms.length) return { groups: [], total: 0 };
  const view = catalogView(catalog, variant);
  const groups = [];
  let total = 0;
  let stepGroup = null;
  let categoryGroup = null;
  for (const entry of view.searchIndex ?? []) {
    if (!terms.every((term) => entry.text.includes(term))) continue;
    total += 1;
    if (total > limit) continue;
    if (stepGroup?.step.id !== entry.stepId) {
      stepGroup = { step: view.stepById.get(entry.stepId), categories: [] };
      groups.push(stepGroup);
      categoryGroup = null;
    }
    if (categoryGroup?.category.id !== entry.categoryId) {
      categoryGroup = { category: view.categoryById.get(entry.categoryId), options: [] };
      stepGroup.categories.push(categoryGroup);
    }
    categoryGroup.options.push(entry.option);
  }
  return { groups, total };
}
