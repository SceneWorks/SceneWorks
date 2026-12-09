// Prompt Builder catalog resolver (SW-7472, feature SW-F401 E6/E8/E21).
//
// The catalog lives in config/manifests/builtin.prompt-builder.json. A category there either
// authors its options or references an existing catalog by its existing id: a style group in
// styles.json, or an appearance axis in builtin.appearance.json. This module turns the manifest
// plus those two sources into one uniform model, step -> category -> option, so the screen and the
// build state never care where an option came from.
//
// The resolver is pure and React-free. It never drops a broken entry silently: an unknown
// reference or a duplicate id is reported in `problems` (and the shipped catalog's test asserts
// there are none).
import manifest from "../../../../../config/manifests/builtin.prompt-builder.json";
import appearanceCatalog from "../../../../../config/manifests/builtin.appearance.json";
import styleCatalog from "../../data/styles.json";

const STYLE_THUMB_BASE = "/style-thumbs";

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

function trimText(value) {
  return typeof value === "string" ? value.trim() : "";
}

function authoredOption(option) {
  return {
    id: option.id,
    title: option.title,
    phrase: trimText(option.phrase),
    tag: trimText(option.tag),
    negative: trimText(option.negative),
    image: option.image ?? null,
    source: { catalog: "authored", id: option.id },
  };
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
      image: null,
      source: { catalog: "appearance", id: entry.id },
    };
  });
}

function resolveCategory(category, sources, problems) {
  const base = { id: category.id, selection: category.selection === "multiple" ? "multiple" : "single" };
  if (Array.isArray(category.options)) {
    return { ...base, title: category.title, options: category.options.map(authoredOption) };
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

/**
 * Resolve a Prompt Builder manifest into `{ version, steps, problems, stepById, categoryById }`.
 * Each step is `{ id, title, categories }`, each category `{ id, stepId, title, selection, options }`
 * and each option `{ id, title, phrase, tag, negative, image, source }`. `problems` lists every
 * unknown reference, empty category and duplicate id; it is empty for a healthy catalog.
 */
export function resolvePromptBuilderCatalog(
  catalogManifest,
  {
    styleGroups = styleCatalog.groups,
    appearanceEntries = appearanceCatalog.entries,
    appearanceProfile = DEFAULT_APPEARANCE_PROFILE,
  } = {},
) {
  const problems = [];
  const sources = { styleGroups, appearanceEntries, appearanceProfile };
  const stepById = new Map();
  const categoryById = new Map();
  const optionIds = new Map();
  const steps = (catalogManifest?.steps ?? []).map((step) => {
    if (stepById.has(step.id)) problems.push(`Step id "${step.id}" is used more than once.`);
    const categories = (step.categories ?? []).map((category) => {
      if (categoryById.has(category.id)) problems.push(`Category id "${category.id}" is used more than once.`);
      const resolved = { ...resolveCategory(category, sources, problems), stepId: step.id };
      if (!resolved.options.length && Array.isArray(category.options)) {
        problems.push(`Category ${category.id} has no options.`);
      }
      for (const option of resolved.options) {
        const owner = optionIds.get(option.id);
        if (owner) {
          problems.push(`Option id "${option.id}" appears in both ${owner} and ${category.id}.`);
        } else {
          optionIds.set(option.id, category.id);
        }
        if (!option.phrase) problems.push(`Option ${option.id} in ${category.id} has no phrase.`);
      }
      categoryById.set(category.id, resolved);
      return resolved;
    });
    const resolvedStep = { id: step.id, title: step.title, categories };
    stepById.set(step.id, resolvedStep);
    return resolvedStep;
  });
  return { version: catalogManifest?.schemaVersion ?? null, steps, problems, stepById, categoryById };
}

// The shipped catalog, resolved once when the builder's code loads.
export const PROMPT_BUILDER_CATALOG = resolvePromptBuilderCatalog(manifest);
