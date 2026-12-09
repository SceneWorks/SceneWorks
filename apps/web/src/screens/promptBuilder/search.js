// Prompt Builder search (SW-7475, feature SW-F401 E12). Filters options across all six steps by
// title and phrase, in the wording of the build's subject variant. Every whitespace-separated term
// must appear (case-insensitive) in the option's title or phrase. Pure and React-free.
import { catalogView } from "./catalog.js";

export function searchTerms(query) {
  return String(query ?? "").toLowerCase().split(/\s+/).filter(Boolean);
}

function matches(option, terms) {
  const haystack = `${option.title} ${option.phrase}`.toLowerCase();
  return terms.every((term) => haystack.includes(term));
}

/**
 * The options matching `query` in `variant`, grouped by step and then category, in catalog order:
 * `[{ step, categories: [{ category, options }] }]`. Steps and categories without a match are left
 * out; an empty query matches nothing.
 */
export function searchCatalog(catalog, variant, query) {
  const terms = searchTerms(query);
  if (!terms.length) return [];
  return catalogView(catalog, variant).steps
    .map((step) => ({
      step,
      categories: step.categories
        .map((category) => ({ category, options: category.options.filter((option) => matches(option, terms)) }))
        .filter((group) => group.options.length),
    }))
    .filter((group) => group.categories.length);
}
