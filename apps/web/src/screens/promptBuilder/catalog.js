// Prompt Builder catalog resolver (SW-7472/SW-7475, feature SW-F401 E6/E7/E8/E13/E21).
//
// The catalog lives in config/manifests/builtin.prompt-builder.json. A category there either
// authors its options or references an existing catalog by its existing id: a style group in
// styles.json, or an appearance axis in builtin.appearance.json. This module turns the manifest
// plus those two sources into one uniform model, step -> category -> option, so the screen and the
// build state never care where an option came from.
//
// Subject variants (E7): every authored Subject, Pose or Clothing category sets `subjectVariants`
// (a resolver problem otherwise, SW-7482), and each of its options carries its wording per variant
// (man, woman, person) and exists only in the variants it lists. The resolver precomputes one *view* per variant: the same steps and
// categories, with every option flattened to that variant's wording and the options the variant
// lacks left out. Option ids are the same in every view, so a selection survives a variant switch
// whenever the new variant offers it. Every consumer that shows or assembles text reads a view
// (`catalogView`); the master `steps` keep variant options as `{ id, title, variants, source }`.
//
// Exclusions (E13) are declared once per pair in the manifest and resolved to
// `{ type: "options", options: [a, b] }` or `{ type: "category", option, category }`.
//
// The resolver is pure and React-free. It never drops a broken entry silently: an unknown
// reference, an unknown exclusion id or a duplicate id is reported in `problems` (and the shipped
// catalog's test asserts there are none).
import manifest from "../../../../../config/manifests/builtin.prompt-builder.json" with { type: "json" };
import appearanceCatalog from "../../../../../config/manifests/builtin.appearance.json" with { type: "json" };
// The style groups come through styleCatalog.js, the module Image Studio already loads: importing
// styles.json directly made the bundler split it into its own chunk, which cost the Image Studio
// route ~1.1 KB brotli (SW-7479).
import { STYLE_GROUPS } from "../../data/styleCatalog.js";

const STYLE_THUMB_BASE = "/style-thumbs";

// Preview tiles (SW-7482): every authored option and appearance entry has a bundled 256 px WebP
// under apps/web/public/prompt-builder/, rendered by scripts/generate-prompt-builder-tiles.mjs. The
// resolver derives each option's image from its step, id and variant, so the manifest names none;
// an `image` the manifest does declare still wins.
export const PROMPT_BUILDER_TILE_BASE = "/prompt-builder";

/**
 * The URL path of an option's preview tile: `<step>/<id>.webp`, `<step>/<variant>/<id>.webp` for
 * one variant of a subject-variant option, or `appearance/<id>.webp` for an appearance entry
 * (keyed by its own id, whichever step references it).
 */
export function promptBuilderTilePath({ stepId, optionId, variant = null, appearance = false }) {
  if (appearance) return `${PROMPT_BUILDER_TILE_BASE}/appearance/${optionId}.webp`;
  return variant
    ? `${PROMPT_BUILDER_TILE_BASE}/${stepId}/${variant}/${optionId}.webp`
    : `${PROMPT_BUILDER_TILE_BASE}/${stepId}/${optionId}.webp`;
}

// Display names for the appearance axes a category may reference.
const APPEARANCE_AXIS_TITLES = Object.freeze({
  camera: "Camera",
  film: "Film",
  look: "Look",
  lighting: "Lighting",
});

// The appearance profile whose wording a referenced entry contributes when no target profile is
// given. Model-specific output (SW-7474) passes the target model's profile instead.
export const DEFAULT_APPEARANCE_PROFILE = "z_image";

// The subject variants (E7) in switcher order, their display names, and the one a fresh build uses.
export const SUBJECT_VARIANTS = Object.freeze(["man", "woman", "person"]);
export const SUBJECT_VARIANT_TITLES = Object.freeze({ man: "Man", woman: "Woman", person: "Person" });
export const DEFAULT_SUBJECT_VARIANT = "person";
// Only these steps may hold variant-dependent categories; Style, Environment and Camera and light
// never depend on the variant. The schema enforces the same rule.
export const VARIANT_STEP_IDS = Object.freeze(["subject", "pose", "clothing"]);

export function isSubjectVariant(value) {
  return SUBJECT_VARIANTS.includes(value);
}

function trimText(value) {
  return typeof value === "string" ? value.trim() : "";
}

// An optional display group within the category (an outfit type, Indoor or Outdoor), kept only when
// the catalog declares one.
function optionGroup(option) {
  return typeof option.group === "string" && option.group.trim() ? { group: option.group.trim() } : {};
}

function authoredOption(option, stepId) {
  return {
    id: option.id,
    title: option.title,
    ...optionGroup(option),
    phrase: trimText(option.phrase),
    tag: trimText(option.tag),
    negative: trimText(option.negative),
    image: option.image ?? promptBuilderTilePath({ stepId, optionId: option.id }),
    source: { catalog: "authored", id: option.id },
  };
}

// A variant option keeps `variants: { [variant]: { phrase, tag, negative, image } }` for the
// variants it exists in, in SUBJECT_VARIANTS order; each view flattens one of them.
function authoredVariantOption(option, stepId) {
  const variants = {};
  for (const variant of SUBJECT_VARIANTS) {
    const form = option.variants?.[variant];
    if (!form) continue;
    variants[variant] = {
      phrase: trimText(form.phrase),
      tag: trimText(form.tag),
      negative: trimText(form.negative),
      image: form.image ?? promptBuilderTilePath({ stepId, optionId: option.id, variant }),
    };
  }
  return { id: option.id, title: option.title, ...optionGroup(option), variants, source: { catalog: "authored", id: option.id } };
}

function styleOptions(group) {
  const overall = {
    id: group.id,
    title: `${group.name} (overall)`,
    phrase: trimText(group.description),
    tag: group.name,
    negative: "",
    image: `${STYLE_THUMB_BASE}/${group.id}.png`,
    source: { catalog: "styles", id: group.id },
  };
  return [
    overall,
    ...group.styles.map((style) => ({
      id: style.id,
      title: style.name,
      phrase: trimText(style.prompt),
      tag: style.name,
      negative: "",
      image: `${STYLE_THUMB_BASE}/${style.id}.png`,
      source: { catalog: "styles", id: style.id },
    })),
  ];
}

function appearanceVariant(entry, profile) {
  return entry.variants?.[profile] ?? Object.values(entry.variants ?? {})[0] ?? null;
}

function appearanceOptions(entries, profile) {
  return entries.map((entry) => {
    const variant = appearanceVariant(entry, profile);
    return {
      id: entry.id,
      title: entry.name,
      phrase: trimText(variant?.prompt),
      tag: entry.name,
      negative: trimText(variant?.negative),
      image: promptBuilderTilePath({ optionId: entry.id, appearance: true }),
      source: { catalog: "appearance", id: entry.id },
    };
  });
}

function resolveCategory(category, stepId, sources, problems) {
  const base = {
    id: category.id,
    selection: category.selection === "multiple" ? "multiple" : "single",
    subjectVariants: category.subjectVariants === true,
    // The most options Roulette picks here in one roll (E14); absent when the catalog declares none.
    ...(Number.isInteger(category.rollMax) ? { rollMax: category.rollMax } : {}),
  };
  if (Array.isArray(category.options)) {
    const resolveOption = base.subjectVariants ? authoredVariantOption : authoredOption;
    return { ...base, title: category.title, options: category.options.map((option) => resolveOption(option, stepId)) };
  }
  const ref = category.ref ?? {};
  if (ref.catalog === "styles") {
    const group = sources.styleGroups.find((item) => item.id === ref.group);
    if (!group) {
      problems.push(`Category ${category.id} references unknown style group "${ref.group}".`);
      return { ...base, title: category.title ?? ref.group ?? category.id, options: [] };
    }
    return { ...base, title: category.title ?? group.name, options: styleOptions(group) };
  }
  if (ref.catalog === "appearance") {
    const entries = sources.appearanceEntries.filter((entry) => entry.axis === ref.axis);
    if (!entries.length) {
      problems.push(`Category ${category.id} references appearance axis "${ref.axis}", which has no entries.`);
    }
    const title = category.title ?? APPEARANCE_AXIS_TITLES[ref.axis] ?? ref.axis ?? category.id;
    return { ...base, title, options: appearanceOptions(entries, sources.appearanceProfile) };
  }
  problems.push(`Category ${category.id} has neither options nor a known catalog reference.`);
  return { ...base, title: category.title ?? category.id, options: [] };
}


// One option as a variant shows it: a variant option flattened to that variant's wording, or null
// when the variant does not offer it. Variant-free options are returned as they are.
function optionInVariant(option, variant) {
  if (!option.variants) return option;
  const form = option.variants[variant];
  return form ? { id: option.id, title: option.title, ...optionGroup(option), ...form, source: option.source } : null;
}

// What search matches for an option: its title, phrase and display group, lowercased once.
export function searchText(option) {
  return [option.title, option.phrase, option.group].filter(Boolean).join(" ").toLowerCase();
}

// `searchIndex` holds, in catalog order, every option the view offers with its title, phrase and
// display group lowercased once here, so a search never re-lowercases the whole catalog per keystroke.
function buildView(steps, variant) {
  const stepById = new Map();
  const categoryById = new Map();
  const searchIndex = [];
  const viewSteps = steps.map((step) => {
    const categories = step.categories.map((category) => {
      const options = category.options.map((option) => optionInVariant(option, variant)).filter(Boolean);
      const viewCategory = { ...category, options };
      categoryById.set(category.id, viewCategory);
      for (const option of options) {
        searchIndex.push({ stepId: step.id, categoryId: category.id, option, text: searchText(option) });
      }
      return viewCategory;
    });
    const viewStep = { ...step, categories };
    stepById.set(step.id, viewStep);
    return viewStep;
  });
  return { variant, steps: viewSteps, stepById, categoryById, searchIndex };
}

function checkOptionText(option, category, problems) {
  if (!option.variants) {
    if (!option.phrase) problems.push(`Option ${option.id} in ${category.id} has no phrase.`);
    return;
  }
  const variants = Object.keys(option.variants);
  if (!variants.length) problems.push(`Option ${option.id} in ${category.id} exists in no subject variant.`);
  for (const variant of variants) {
    if (!option.variants[variant].phrase) problems.push(`Option ${option.id} in ${category.id} has no ${variant} phrase.`);
  }
}

// Resolve the manifest's exclusions against the resolved ids. A pair is declared once and applies
// both ways; declaring the same pair again (in either order) is reported, as is any unknown id.
function resolveExclusions(declared, categoryIdByOption, categoryById, problems) {
  const exclusions = [];
  const seen = new Set();
  for (const entry of Array.isArray(declared) ? declared : []) {
    let exclusion;
    let key;
    if (Array.isArray(entry?.options)) {
      const [first, second] = entry.options;
      if (entry.options.length !== 2 || first === second) {
        problems.push(`Exclusion [${entry.options.join(", ")}] must name two different options.`);
        continue;
      }
      const unknown = entry.options.filter((id) => !categoryIdByOption.has(id));
      if (unknown.length) {
        problems.push(`Exclusion [${first}, ${second}] names unknown option ${unknown.map((id) => `"${id}"`).join(" and ")}.`);
        continue;
      }
      exclusion = { type: "options", options: [first, second] };
      key = `options ${[first, second].sort().join(" / ")}`;
    } else {
      const { option, category } = entry ?? {};
      const unknown = [
        categoryIdByOption.has(option) ? null : `option "${option}"`,
        categoryById.has(category) ? null : `category "${category}"`,
      ].filter(Boolean);
      if (unknown.length) {
        problems.push(`Exclusion ${option} / ${category} names unknown ${unknown.join(" and ")}.`);
        continue;
      }
      if (categoryIdByOption.get(option) === category) {
        problems.push(`Exclusion ${option} / ${category} excludes the option's own category.`);
        continue;
      }
      exclusion = { type: "category", option, category };
      key = `category ${option} / ${category}`;
    }
    if (seen.has(key)) {
      problems.push(`Exclusion ${key} is declared more than once.`);
      continue;
    }
    seen.add(key);
    exclusions.push(exclusion);
  }
  return exclusions;
}

/**
 * Resolve a Prompt Builder manifest into
 * `{ version, steps, problems, stepById, categoryById, categoryIdByOption, exclusions, views }`.
 * Each step is `{ id, title, categories }` plus `rollAs` when the catalog declares one, each category
 * `{ id, stepId, title, selection, subjectVariants, options }`, plus `rollMax` when the catalog
 * declares one. A variant-free option is
 * `{ id, title, phrase, tag, negative, image, source }`; a variant option is
 * `{ id, title, variants, source }`. Either carries `group` (its display group) when declared. `views[variant]` is
 * `{ variant, steps, stepById, categoryById, searchIndex }` with every option in that variant's
 * wording (read it through `catalogView`). `exclusions` holds
 * `{ type: "options", options: [a, b] }` and `{ type: "category", option, category }` entries.
 * `problems` lists every unknown reference, empty category, duplicate id, misplaced variant category
 * and bad exclusion; it is empty for a healthy catalog.
 */
export function resolvePromptBuilderCatalog(
  catalogManifest,
  {
    styleGroups = STYLE_GROUPS,
    appearanceEntries = appearanceCatalog.entries,
    appearanceProfile = DEFAULT_APPEARANCE_PROFILE,
  } = {},
) {
  const problems = [];
  const sources = { styleGroups, appearanceEntries, appearanceProfile };
  const stepById = new Map();
  const categoryById = new Map();
  const categoryIdByOption = new Map();
  const steps = (catalogManifest?.steps ?? []).map((step) => {
    if (stepById.has(step.id)) problems.push(`Step id "${step.id}" is used more than once.`);
    const categories = (step.categories ?? []).map((category) => {
      if (categoryById.has(category.id)) problems.push(`Category id "${category.id}" is used more than once.`);
      const resolved = { ...resolveCategory(category, step.id, sources, problems), stepId: step.id };
      if (resolved.subjectVariants && !VARIANT_STEP_IDS.includes(step.id)) {
        problems.push(`Category ${category.id} depends on the subject variant, which step ${step.id} does not allow.`);
      }
      // SW-7482: in a variant step every authored category is variant-aware, so each variant has its
      // own wording and preview tile and none falls back to a shared one.
      if (!resolved.subjectVariants && VARIANT_STEP_IDS.includes(step.id) && Array.isArray(category.options)) {
        problems.push(`Category ${category.id} in step ${step.id} must depend on the subject variant.`);
      }
      if (!resolved.options.length && Array.isArray(category.options)) {
        problems.push(`Category ${category.id} has no options.`);
      }
      for (const option of resolved.options) {
        const owner = categoryIdByOption.get(option.id);
        if (owner) {
          problems.push(`Option id "${option.id}" appears in both ${owner} and ${category.id}.`);
        } else {
          categoryIdByOption.set(option.id, category.id);
        }
        checkOptionText(option, category, problems);
      }
      categoryById.set(category.id, resolved);
      return resolved;
    });
    // How Roulette fills the step ("each" or "one", E14); absent when the catalog declares none.
    const resolvedStep = { id: step.id, title: step.title, ...(step.rollAs ? { rollAs: step.rollAs } : {}), categories };
    stepById.set(step.id, resolvedStep);
    return resolvedStep;
  });
  const exclusions = resolveExclusions(catalogManifest?.exclusions, categoryIdByOption, categoryById, problems);
  const views = Object.fromEntries(SUBJECT_VARIANTS.map((variant) => [variant, buildView(steps, variant)]));
  return {
    version: catalogManifest?.schemaVersion ?? null,
    steps,
    problems,
    stepById,
    categoryById,
    categoryIdByOption,
    exclusions,
    views,
  };
}

/**
 * The catalog as one subject variant shows it: `{ variant, steps, stepById, categoryById }` with
 * every option in that variant's wording and the options the variant lacks left out. An unknown
 * variant falls back to the default one.
 */
export function catalogView(catalog, variant) {
  return catalog.views?.[variant] ?? catalog.views?.[DEFAULT_SUBJECT_VARIANT] ?? catalog;
}

// The options a category offers in `variant`, in that variant's wording.
export function availableOptions(catalog, variant, categoryId) {
  return catalogView(catalog, variant).categoryById.get(categoryId)?.options ?? [];
}

// Whether `variant` offers this option. A variant-free option is offered by every variant.
export function isOptionAvailable(catalog, variant, categoryId, optionId) {
  return availableOptions(catalog, variant, categoryId).some((option) => option.id === optionId);
}

// The variants that offer an option, in SUBJECT_VARIANTS order; none for an unknown id.
export function optionVariants(catalog, categoryId, optionId) {
  return SUBJECT_VARIANTS.filter((variant) => isOptionAvailable(catalog, variant, categoryId, optionId));
}

// The shipped catalog, resolved once when the builder's code loads.
export const PROMPT_BUILDER_CATALOG = resolvePromptBuilderCatalog(manifest);
