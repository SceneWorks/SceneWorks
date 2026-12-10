// Model settings reference (SW-7495): builds one help topic per studio from the generated option
// panel schemas (apps/web/src/optionPanels/*PanelSchema.json), the native model catalog fixture
// (apps/web/src/testUtils/catalogBaseline/candidate-catalog.json, what /api/v1/models serves)
// and hand-written explanations (docs/help/reference/explanations/<studio>.json).
//
// Pure: the inputs are passed in. `npm run gen:help-reference` writes the topics
// (apps/web/scripts/generate-model-settings-reference.mjs) and modelSettingsReference.test.js
// fails when the committed topics are stale or a "complete" studio lacks an explanation.
//
// A control is one schema entry, identified by its option id (`advanced.steps`), however many
// models show it. A studio lists:
//   - entries of its own schema list (`image`, `document`, ...) that a panel places: the entry has
//     a `ui.group` (the settings tab it sits in), or it is a top-level entry drawn by a custom
//     renderer (a dedicated editor such as the pose editor). With `select: "fields"`, for schema
//     slices that carry no groups (Character Test, Training), every settable field counts: each
//     leaf entry, and each custom-renderer editor, but not an object container itself;
//   - entries of the `shared` list that are placed in one of the studio's own groups (or, with
//     `sharedEditors`, drawn by a top-level custom renderer) and that at least one of the studio's
//     models exposes.
// Entries with `intent: "context"` are bookkeeping the app fills in (project id, versions,
// hashes), never controls. Sub-fields of a control are explained inside its parent's section.
//
// A model exposes a control when its catalog entry satisfies the entry's `appliesWhen` predicate,
// evaluated with the shipped panel evaluator (optionPanels/predicates.js) for some operation.

import { evaluatePredicate } from "../optionPanels/predicates.js";
import { headingAnchor } from "./helpSlug.js";

const IMAGE_MODEL = (model) => model.type === "image" && !model.componentOnly && !model.hidden;

export const MODEL_SETTINGS_STUDIOS = Object.freeze([
  {
    studio: "image",
    topicId: "image-model-settings",
    title: "Image Studio model settings",
    pageTopic: "image-studio",
    pageName: "Image Studio",
    subject: "Image Studio setting",
    populationName: "Image Studio models",
    schema: "imagePanelSchema.json",
    lists: ["shared", "image"],
    groups: { model: "Model & output", sampling: "Sampling", finish: "Upscale & finish" },
    otherGroup: "Model-specific editors",
    select: "placed",
    sharedEditors: true,
    population: IMAGE_MODEL,
    keywords: ["image settings", "sampling", "steps", "guidance", "sampler", "scheduler", "seed", "upscale", "hires fix"],
    order: 110,
  },
  {
    studio: "document",
    topicId: "document-model-settings",
    title: "Document Studio model settings",
    pageTopic: "document-studio",
    pageName: "Document Studio",
    subject: "Document Studio setting",
    populationName: "Document Studio models",
    schema: "documentPanelSchema.json",
    lists: ["shared", "document"],
    groups: { document: null },
    select: "placed",
    population: (model) => (model.capabilities ?? []).includes("interleave") && !model.hidden,
    keywords: ["document settings", "interleave", "max images", "system prompt", "reference guidance"],
    order: 120,
  },
  {
    studio: "character",
    topicId: "character-model-settings",
    title: "Character test settings",
    pageTopic: "characters",
    pageName: "Characters",
    subject: "character test setting",
    populationName: "image models",
    schema: "characterPanelSchema.json",
    lists: ["character"],
    groups: {},
    select: "fields",
    population: IMAGE_MODEL,
    keywords: ["character test", "test character", "look", "count", "resolution"],
    order: 130,
  },
  {
    studio: "video",
    topicId: "video-model-settings",
    title: "Video Studio model settings",
    pageTopic: "video-studio",
    pageName: "Video Studio",
    subject: "Video Studio setting",
    populationName: "Video Studio models",
    schema: "videoPanelSchema.json",
    lists: ["shared", "video"],
    groups: { model: "Model & output", sampling: "Sampling", simpleVideo: "Simple UI settings", upscale: "Upscale" },
    otherGroup: "Model-specific editors",
    select: "placed",
    sharedEditors: true,
    population: (model) => model.type === "video" && !model.componentOnly && !model.hidden,
    keywords: ["video settings", "sampling", "steps", "guidance", "duration", "frames"],
    order: 140,
  },
  {
    studio: "audio",
    topicId: "audio-model-settings",
    title: "Audio Studio model settings",
    pageTopic: "audio-studio",
    pageName: "Audio Studio",
    subject: "Audio Studio setting",
    populationName: "Audio Studio models",
    schema: "audioPanelSchema.json",
    lists: ["audio"],
    groups: { simpleAudio: "Main settings", audio: "Music and edit", audioAdvanced: "Advanced" },
    otherGroup: "Model-specific editors",
    select: "placed",
    population: (model) => model.type === "audio" && !model.componentOnly && !model.hidden,
    keywords: ["audio settings", "speech", "music", "steps", "guidance", "lyrics"],
    order: 150,
  },
  {
    studio: "training",
    topicId: "training-model-settings",
    title: "Training Studio settings",
    pageTopic: "training-studio",
    pageName: "Training Studio",
    subject: "Training Studio setting",
    populationName: "training targets",
    schema: "trainingPanelSchema.json",
    lists: ["training"],
    groups: {},
    select: "fields",
    trainingTargets: true,
    keywords: ["training settings", "LoRA training", "learning rate", "rank", "optimizer"],
    order: 160,
  },
]);

// The operations a predicate tests, so exposure means "for some operation".
function predicateOperations(predicate, out = new Set()) {
  if (predicate && typeof predicate === "object") {
    if (typeof predicate.operation === "string") out.add(predicate.operation);
    for (const value of Object.values(predicate)) {
      if (Array.isArray(value)) value.forEach((item) => predicateOperations(item, out));
      else if (value && typeof value === "object") predicateOperations(value, out);
    }
  }
  return out;
}

function exposes(entry, item, trainingTargets) {
  const operations = ["", ...predicateOperations(entry.appliesWhen)];
  return operations.some((operation) =>
    evaluatePredicate(
      entry.appliesWhen,
      trainingTargets ? { operation, target: item } : { operation, model: item, features: item.features ?? {} },
    ),
  );
}

export function modelDisplayName(model) {
  return model.ui?.label ?? model.name ?? model.id;
}

function byName(a, b) {
  return a.localeCompare(b, "en", { sensitivity: "base" }) || a.localeCompare(b);
}

function isInside(id, parent) {
  return parent !== id && (id.startsWith(`${parent}.`) || id.startsWith(`${parent}[]`));
}

function isNestedIn(id, ids) {
  for (const parent of ids) if (isInside(id, parent)) return true;
  return false;
}

// Where an entry sits in the request: its id, unless the schema gives an explicit `location`
// (`training.advanced.baseTier` lives at `training.config.advanced.baseTier`).
function pathOf(entry) {
  return entry.location && entry.key ? `${entry.location}.${entry.key}` : entry.id;
}

// The studio's population: catalog models, or training targets for Training.
export function studioPopulation(config, catalog) {
  if (config.trainingTargets) return [...(catalog.trainingTargets?.targets ?? [])];
  return (catalog.models ?? []).filter(config.population);
}

// The studio's controls, in schema order: `[{ id, entry, list, group, models, modelsFrom }]`.
// `models` are display names of the studio models that expose the control; when none does,
// `modelsFrom: "catalog"` lists other catalog models whose entry turns it on (an upscaler, say).
export function selectStudioControls(config, schema, catalog) {
  const custom = new Set(schema.customRenderers ?? []);
  const lists = config.lists.map((list) => ({ list, entries: schema[list] ?? [] }));
  const all = lists.flatMap(({ entries }) => entries);
  const paths = new Set(all.map(pathOf));
  const editors = all.filter((entry) => custom.has(entry.ui?.renderer)).map(pathOf);
  const settable = all.filter((entry) => entry.intent !== "context").map(pathOf);
  const population = studioPopulation(config, catalog);
  const groups = config.groups ?? {};
  const controls = [];
  for (const { list, entries } of lists) {
    for (const entry of entries) {
      if (entry.intent === "context") continue;
      const path = pathOf(entry);
      const nested = isNestedIn(path, paths);
      const group = entry.ui?.group ?? "";
      const isEditor = custom.has(entry.ui?.renderer);
      const editor = !nested && isEditor;
      let selected;
      if (list === "shared") selected = Object.hasOwn(groups, group) || (!group && editor && Boolean(config.sharedEditors));
      else if (config.select === "fields") {
        // Every settable field: a leaf, or a dedicated editor; containers give way to their
        // fields, and an editor's own fields are explained in its section.
        const insideEditor = editors.some((parent) => isInside(path, parent));
        const container = settable.some((child) => isInside(child, path));
        selected = Boolean(group) || (!insideEditor && (isEditor || !container));
      } else selected = Boolean(group) || editor;
      if (!selected) continue;
      const exposing = population.filter((item) => exposes(entry, item, config.trainingTargets));
      if (list === "shared" && exposing.length === 0) continue;
      let models = exposing.map(modelDisplayName).sort(byName);
      const excluded = population.filter((item) => !exposing.includes(item)).map(modelDisplayName).sort(byName);
      let modelsFrom = "studio";
      if (!models.length && !config.trainingTargets) {
        models = (catalog.models ?? []).filter((model) => exposes(entry, model, false)).map(modelDisplayName).sort(byName);
        modelsFrom = "catalog";
      }
      controls.push({ id: entry.id, entry, list, group, models, excluded, modelsFrom, populationSize: population.length });
    }
  }
  return controls;
}

// ---- Markdown -------------------------------------------------------------------------------

function code(value) {
  return `\`${String(value).replace(/`/g, "'")}\``;
}

// Schema text as Markdown: a raw identifier (`max_sequence_length`, `INTERLEAVE_SYSTEM_MESSAGE`)
// goes in backticks so the help renderer does not read its underscores or asterisks as emphasis.
function prose(text) {
  const plain = String(text).replace(/`[^`]*`/g, "");
  return /_/.test(plain) || /\*[^*]+\*/.test(plain) ? code(text) : String(text);
}

function literalValue(raw) {
  try {
    return JSON.parse(raw);
  } catch {
    return raw;
  }
}

function formatValue(value) {
  if (typeof value === "boolean") return value ? "on" : "off";
  if (Array.isArray(value)) return value.length ? value.map((item) => code(JSON.stringify(item))).join(", ") : "none";
  if (value && typeof value === "object") return Object.keys(value).length ? code(JSON.stringify(value)) : "none";
  if (value === "") return "empty";
  return code(value);
}

// `modelNames` maps catalog model ids to display names, so a default model reads as its name.
export function describeDefault(rule, modelNames = new Map()) {
  if (rule == null || rule === "absent") return null;
  if (rule === "required") return "required (no default)";
  if (typeof rule !== "object") return null;
  if ("literal" in rule) {
    const value = literalValue(rule.literal);
    if (typeof value === "string" && modelNames.has(value)) return `${modelNames.get(value)} (${code(value)})`;
    return formatValue(value);
  }
  if ("model" in rule) return `the selected model's default (${code(rule.model)})`;
  if ("target" in rule) return `the training target's default (${code(rule.target)})`;
  if ("inherit" in rule) return `inherits the ${prose(rule.inherit)}`;
  if ("provider" in rule) return `chosen by the model runtime (${prose(rule.provider)})`;
  return null;
}

function describeRange(ui) {
  const { min, max, step } = ui ?? {};
  if (min === undefined && max === undefined) return null;
  let text;
  if (min !== undefined && max !== undefined) text = `${min} to ${max}`;
  else if (min !== undefined) text = `${min} or more`;
  else text = `up to ${max}`;
  return step !== undefined && step !== "any" ? `${text}, in steps of ${step}` : text;
}

function describeChoices(shape) {
  if (!shape || typeof shape !== "object" || typeof shape.oneOf !== "string") return null;
  const choices = shape.oneOf.split("|").map((choice) => choice.trim()).filter(Boolean);
  return choices.length ? choices.map(code).join(", ") : null;
}

function describeModels(control, config) {
  const count = control.models.length;
  if (control.modelsFrom === "catalog") {
    return count
      ? `none of the ${config.populationName} turns this on by itself; it follows ${control.models.map(prose).join(", ")}.`
      : `no model in the current catalog turns this on.`;
  }
  if (count === control.populationSize) return `all ${count} ${config.populationName}.`;
  // Name the shorter side, so a control nearly every model has reads as its exceptions.
  if (count > control.populationSize / 2) {
    return `${count} of ${control.populationSize}, all except ${control.excluded.map(prose).join(", ")}.`;
  }
  return `${count} of ${control.populationSize}: ${control.models.map(prose).join(", ")}.`;
}

function explanationOf(explanations, id) {
  const value = explanations?.controls?.[id];
  if (typeof value === "string") return { text: value };
  if (value && typeof value === "object") return { text: value.text ?? "", heading: value.heading };
  return null;
}

// Headings for every section, unique by anchor: the visible label (or the explanation's
// `heading`), suffixed with the option id where two sections would share an anchor.
function assignHeadings(controls, groupHeadings, explanations) {
  const wanted = controls.map((control) => explanationOf(explanations, control.id)?.heading ?? control.entry.ui?.label ?? control.id);
  const counts = new Map();
  for (const text of [...wanted, ...groupHeadings]) {
    const anchor = headingAnchor(text);
    counts.set(anchor, (counts.get(anchor) ?? 0) + 1);
  }
  return wanted.map((text, index) => (counts.get(headingAnchor(text)) > 1 ? `${text} (${controls[index].id})` : text));
}

function frontMatter(config) {
  const keywords = [...config.keywords].map((word) => (/[,[\]"]/.test(word) ? JSON.stringify(word) : word));
  return [
    "---",
    `id: ${config.topicId}`,
    `title: ${config.title}`,
    "kind: reference",
    `summary: What each ${config.subject} does, its range and default, and which ${config.trainingTargets ? "training targets" : "models"} offer it.`,
    `keywords: [${keywords.join(", ")}]`,
    `related: [${config.pageTopic}]`,
    "appliesTo: []",
    `order: ${config.order}`,
    "---",
  ].join("\n");
}

function defaultIntro(config) {
  return `This reference lists the settings ${config.pageName} draws from each model's option schema. Which of them you see depends on the selected ${config.trainingTargets ? "training target" : "model"}; each section names the ${config.trainingTargets ? "targets" : "models"} that offer it. For the page itself, see [${config.pageName}](help:${config.pageTopic}).`;
}

function controlSection(control, heading, level, { explanations, config, modelNames }) {
  const lines = [`${"#".repeat(level)} ${prose(heading)}`, ""];
  const explanation = explanationOf(explanations, control.id);
  if (explanation?.text?.trim()) lines.push(explanation.text.trim(), "");
  const facts = [];
  const def = describeDefault(control.entry.default, modelNames);
  if (def) facts.push(`- **Default:** ${def}`);
  const range = describeRange(control.entry.ui);
  if (range) facts.push(`- **Range:** ${range}`);
  const choices = describeChoices(control.entry.shape);
  if (choices) facts.push(`- **Choices:** ${choices}`);
  facts.push(`- **${config.trainingTargets ? "Targets" : "Models"}:** ${describeModels(control, config)}`);
  facts.push(`- **Setting key:** ${code(control.id)}`);
  lines.push(...facts, "");
  return lines;
}

// One studio's topic text and the facts the checks need.
export function buildStudioReference(config, { schema, catalog, explanations }) {
  const controls = selectStudioControls(config, schema, catalog);
  const controlIds = new Set(controls.map((control) => control.id));
  const errors = [];
  for (const id of Object.keys(explanations?.controls ?? {})) {
    if (!controlIds.has(id)) errors.push(`docs/help/reference/explanations/${config.studio}.json: "${id}" is not one of the ${config.pageName} controls (renamed or removed?)`);
    const value = explanations.controls[id];
    if (typeof value !== "string" && !(value && typeof value === "object" && typeof value.text === "string")) {
      errors.push(`docs/help/reference/explanations/${config.studio}.json: "${id}" must be a string or { "text", "heading" }`);
    }
  }
  const missing = controls.filter((control) => !explanationOf(explanations, control.id)?.text?.trim()).map((control) => control.id);

  const groupLabels = config.groups ?? {};
  const grouped = Object.values(groupLabels).some(Boolean);
  const bucketOf = (control) => (grouped ? groupLabels[control.group] ?? config.otherGroup : null);
  const order = grouped ? [...new Set([...Object.values(groupLabels), config.otherGroup])] : [null];
  const buckets = order.map((label) => ({ label, controls: controls.filter((control) => bucketOf(control) === label) })).filter((bucket) => bucket.controls.length);
  const ordered = buckets.flatMap((bucket) => bucket.controls);
  const headings = assignHeadings(ordered, buckets.map((bucket) => bucket.label).filter(Boolean), explanations);
  const headingOf = new Map(ordered.map((control, index) => [control.id, headings[index]]));

  const modelNames = new Map((catalog.models ?? []).map((model) => [model.id, modelDisplayName(model)]));
  const body = [frontMatter(config), "", (explanations?.intro ?? defaultIntro(config)).trim(), ""];
  for (const bucket of buckets) {
    if (bucket.label) body.push(`## ${bucket.label}`, "");
    for (const control of bucket.controls) {
      body.push(...controlSection(control, headingOf.get(control.id), bucket.label ? 3 : 2, { explanations, config, modelNames }));
    }
  }
  const text = `${body.join("\n").replace(/\n+$/, "")}\n`;
  const anchors = Object.fromEntries(ordered.map((control) => [control.id, headingAnchor(headingOf.get(control.id))]));
  return {
    studio: config.studio,
    path: `reference/model-settings/${config.studio}.md`,
    text,
    controls: ordered.map((control) => control.id),
    anchors,
    missing,
    complete: explanations?.complete === true,
    errors,
  };
}

// Every studio's reference. `schemas` maps schema file name -> parsed JSON; `explanations` maps
// studio -> parsed explanations file (or undefined).
export function buildModelSettingsReference({ schemas, catalog, explanations }) {
  return MODEL_SETTINGS_STUDIOS.map((config) =>
    buildStudioReference(config, { schema: schemas[config.schema], catalog, explanations: explanations[config.studio] }),
  );
}
