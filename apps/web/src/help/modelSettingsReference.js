// Model settings reference (SW-7495): builds one help topic per studio from the generated option
// panel schemas (apps/web/src/optionPanels/*PanelSchema.json), the studio panel sources, the native
// model catalog fixture (apps/web/src/testUtils/catalogBaseline/candidate-catalog.json, what
// /api/v1/models serves) and hand-written explanations (docs/help/reference/explanations/<studio>.json).
//
// Pure: the inputs are passed in. `npm run gen:help-reference` writes the topics
// (apps/web/scripts/generate-model-settings-reference.mjs) and modelSettingsReference.test.js
// fails when the committed topics are stale, a "complete" studio lacks an explanation, or a
// control's model list cannot be worked out.
//
// A control is one option id (`advanced.steps`), however many models show it. A studio lists the
// option ids its panel files draw (`panels`), read from their source:
//   - `id: "<option id>"` items of a GeneratedOptionPanel (a `skipPredicate: true` item bypasses
//     the option's `appliesWhen`);
//   - `<REGISTRY>.require("<option id>")` / `.byId(...)` lookups, drawn straight through
//     GeneratedOptionControl, which never tests `appliesWhen`;
//   - template lookups (`require(`training.advanced.${field}`)`): each option id the template
//     spells with values the same file names, as a string literal (`field="saveEvery"`,
//     `["nan_loss_tolerance", ...]`) or another template string (`${prefix}Weight`);
//   - `handRendered` ids (studioControlGates.js): fields a studio builds by hand for an option id.
// The schema's `intent` does not decide anything: an entry a panel draws is a control even when the
// schema calls it context. A field drawn inside a custom-renderer editor is explained in the
// editor's section, and an object container gives way to the fields drawn for it.
//
// A control's model list: for a control drawn through its `appliesWhen`, the models that satisfy it
// (the shipped evaluator, optionPanels/predicates.js, for some operation), narrowed by the studio
// gate when there is one; for a control drawn without it, the studio gate alone
// (studioControlGates.js). A bypassed control without a gate, a gate for a control the studio no
// longer draws, and a control no model shows are all errors.

import { evaluatePredicate } from "../optionPanels/predicates.js";
import { CHARACTER_UI_ONLY_SPECS } from "../optionPanels/characterUiSpecs.js";
import { headingAnchor } from "./helpSlug.js";
import { STUDIO_CONTROL_GATES } from "./studioControlGates.js";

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
    schemas: ["imagePanelSchema.json"],
    lists: ["shared", "image"],
    panels: [
      "screens/ImageStudio.jsx",
      "screens/imageStudio/ImageCharacterReferences.jsx",
      "screens/imageStudio/ImageModelSettings.jsx",
      "screens/imageStudio/ImageSamplingSettings.jsx",
      "screens/imageStudio/ImageFinishSettings.jsx",
      "screens/imageStudio/ImageLookSettings.jsx",
      "screens/imageStudio/ImagePromptComposer.jsx",
      "components/ControlPanel.jsx",
    ],
    groups: { model: "Model & output", sampling: "Sampling", finish: "Upscale & finish" },
    otherGroup: "Model-specific editors",
    sectionOf: (id) => (/^image\.(upscale|hiresFix)\./.test(id) ? "finish" : undefined),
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
    schemas: ["documentPanelSchema.json"],
    lists: ["shared", "document"],
    panels: ["screens/DocumentStudio.jsx"],
    groups: {},
    population: (model) => (model.capabilities ?? []).includes("interleave") && !model.hidden,
    keywords: ["document settings", "interleave", "max images", "size", "system prompt", "reference guidance"],
    order: 120,
  },
  {
    studio: "character",
    topicId: "character-model-settings",
    title: "Characters model settings",
    pageTopic: "characters",
    pageName: "Characters",
    subject: "Characters model setting",
    populationName: "image models",
    schemas: ["characterPanelSchema.json", "imagePanelSchema.json"],
    lists: ["character", "shared", "image"],
    extraSpecs: CHARACTER_UI_ONLY_SPECS,
    panels: ["screens/characterPanels.jsx", "components/CharacterAdvancedOptions.jsx"],
    groups: { test: "Test tab", generation: "Angle set and pose generation" },
    sectionOf: (id) => (id.startsWith("characterTest.") ? "test" : "generation"),
    population: IMAGE_MODEL,
    keywords: ["character test", "angle set", "pose", "reference strength", "identity structure", "resolution"],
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
    schemas: ["videoPanelSchema.json"],
    lists: ["shared", "video"],
    panels: [
      "screens/videoStudio/VideoModelOutputSettings.jsx",
      "screens/videoStudio/VideoSamplingSettings.jsx",
      "screens/videoStudio/VideoStyleSettings.jsx",
      "screens/videoStudio/VideoCharacterLoraSettings.jsx",
      "screens/ReplacePersonPanel.jsx",
      "screens/VideoUpscalePanel.jsx",
    ],
    groups: { model: "Model & output", sampling: "Sampling", simpleVideo: "Simple UI settings", upscale: "Upscale" },
    otherGroup: "Model-specific editors",
    sectionOf: (id) => (id === "video.seed" ? "sampling" : id.startsWith("videoUpscale.") ? "upscale" : undefined),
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
    schemas: ["audioPanelSchema.json"],
    lists: ["audio"],
    panels: [
      "screens/AudioStudio.jsx",
      "screens/audioStudio/AudioGenerationSettings.jsx",
      "screens/audioStudio/AudioAdvancedPanel.jsx",
      "screens/audioYueControls.jsx",
    ],
    groups: { simpleAudio: "Main settings", audio: "Music and edit", audioAdvanced: "Advanced" },
    otherGroup: "Model-specific editors",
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
    schemas: ["trainingPanelSchema.json"],
    lists: ["training"],
    panels: [
      "screens/training/ConfigureJobPanel.jsx",
      "screens/training/IrisTaskOptions.jsx",
      "screens/training/IrisTrainingOptions.jsx",
      "screens/training/IrisCurriculaOptions.jsx",
    ],
    groups: {},
    trainingTargets: true,
    keywords: ["training settings", "LoRA training", "learning rate", "rank", "optimizer"],
    order: 160,
  },
]);

// Source files that draw generated options but belong to no studio topic above, with the reason.
// modelSettingsReference.test.js fails on a file that draws options and is in neither list.
export const OTHER_OPTION_SURFACES = Object.freeze({
  "screens/CharacterStudio.jsx": "the character details form (name, type, identity, notes), not model settings",
  "screens/PresetManagerScreen.jsx": "the Presets page",
  "screens/presets/PresetAdvancedSection.jsx": "the Presets page",
  "components/editor/FilmRenderOptions.jsx": "the film editor's render options",
  "components/WorkflowDropPanel.jsx": "the workflow import panel",
  "components/IrisRestoreControls.jsx": "inside the `image.upscale.scale` Iris restore editor",
  "components/MossImageEditControls.jsx": "inside the `advanced.mossImageEdit` editor",
  "components/MossEditSamplingControls.jsx": "the Image Editor's MOSS edit settings, which repeat Image Studio's controls",
  "components/PagControl.jsx": "the `advanced.pag` editor",
  "screens/imageStudio/imageOptionRenderers.jsx": "Image Studio's custom-renderer editors",
  "screens/VideoStudio.jsx": "evaluates VIDEO_OPTION_REGISTRY applicability for Video Studio submission; controls are drawn in its panels",
  "screens/yue2Lab/Yue2GenerationSettings.jsx": "inside the `yue2.kind` Song Lab editor",
  "screens/yue2Lab/Yue2AdvancedPanel.jsx": "inside the `yue2.kind` Song Lab editor",
  "simple/SimpleImageStudio.jsx": "the Simple UI, which shows a subset of Image Studio's controls",
  "simple/SimpleVideoStudio.jsx": "the Simple UI, which shows a subset of Video Studio's controls",
  "simple/SimpleAudioStudio.jsx": "the Simple UI, which shows a subset of Audio Studio's controls",
});

// Whether a source file draws generated options (the files OTHER_OPTION_SURFACES and the studio
// `panels` lists must between them cover).
export function drawsGeneratedOptions(text) {
  return /\b(GeneratedOptionPanel|GeneratedOptionControl)\b|[A-Z_]+_OPTION_REGISTRY\b/.test(text);
}

// The option ids a panel source draws: `Map<id, { bypass }>`, plus its template lookups.
export function scanPanelSource(text) {
  const ids = new Map();
  const note = (id, bypass) => ids.set(id, { bypass: Boolean(ids.get(id)?.bypass || bypass) });
  for (const match of text.matchAll(/\bid:\s*"([^"]+)"/g)) {
    const rest = text.slice(match.index + match[0].length, match.index + match[0].length + 800);
    const stop = rest.search(/\bbinding:|\bid:\s*"|\brender:/);
    note(match[1], /\bskipPredicate:\s*true/.test(stop >= 0 ? rest.slice(0, stop) : rest));
  }
  for (const match of text.matchAll(/OPTION_REGISTRY\.(?:require|byId)\(\s*"([^"]+)"\s*\)/g)) note(match[1], true);
  const templates = [...text.matchAll(/OPTION_REGISTRY\.(?:require|byId)\(\s*`([^`]+)`\s*\)/g)].map((match) => match[1]);
  // What a template lookup's `${...}` can stand for: the file's string literals and its other
  // template strings (`${prefix}Weight` stands for every "...Weight" key).
  const literals = new Set([...text.matchAll(/"([^"\n]*)"|'([^'\n]*)'/g)].map((match) => match[1] ?? match[2]));
  const patterns = [...text.matchAll(/`([^`\n]*\$\{[^`\n]*)`/g)]
    .map((match) => match[1])
    .filter((template) => !templates.includes(template) && template.replace(/\$\{[^}]*\}/g, "").length > 0)
    .map((template) => new RegExp(`^${templateParts(template).map(escapeRegExp).join(".+")}$`));
  const names = (value) => literals.has(value) || patterns.some((pattern) => pattern.test(value));
  return { ids, templates, names };
}

const templateParts = (template) => template.split(/\$\{[^}]*\}/);
const escapeRegExp = (text) => text.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");

// Every way `template` spells `id`, as the list of values its `${...}` holes take.
function templateSplits(template, id) {
  const parts = templateParts(template);
  const splits = [];
  const walk = (rest, index, values) => {
    if (index === parts.length - 1) {
      if (rest === "") splits.push(values);
      return;
    }
    const next = parts[index + 1];
    for (let end = 1; end <= rest.length; end += 1) {
      const after = rest.slice(end);
      if (after.startsWith(next)) walk(after.slice(next.length), index + 1, [...values, rest.slice(0, end)]);
    }
  };
  if (id.startsWith(parts[0])) walk(id.slice(parts[0].length), 0, []);
  return splits;
}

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

// The option entries a studio can draw, in schema order, the first occurrence of an id winning.
function studioSpecs(config, schemas) {
  const specs = new Map();
  const custom = new Set();
  for (const file of config.schemas) {
    const schema = schemas[file] ?? {};
    for (const renderer of schema.customRenderers ?? []) custom.add(renderer);
    for (const list of config.lists) for (const entry of schema[list] ?? []) if (!specs.has(entry.id)) specs.set(entry.id, entry);
  }
  for (const entry of config.extraSpecs ?? []) if (!specs.has(entry.id)) specs.set(entry.id, entry);
  return { specs, custom };
}

// A control's studio gate: its own entry, else the studio's `match` rule for a family of ids.
export function gateFor(gates, id) {
  return gates?.gates?.[id] ?? gates?.match?.(id);
}

// Whether a gate shows the control for `item` in some env of the studio.
export function gateShows(gates, gate, item, catalog) {
  return (gates.envs ?? [{}]).some(
    (env) => (gate.standalone || !gates.available || gates.available(item, env)) && gate(item, { ...env, catalog }),
  );
}

// The studio's controls, in schema order, `[{ id, entry, group, bypass, models, excluded,
// populationSize }]`, and the `errors` found working them out.
export function selectStudioControls(config, { schemas, catalog, panelSources, gates = STUDIO_CONTROL_GATES[config.studio] }) {
  const errors = [];
  const { specs, custom } = studioSpecs(config, schemas);
  const isEditor = (entry) => custom.has(entry.ui?.renderer);
  const lastKey = (id) => id.split(".").pop();

  const drawn = new Map();
  const draw = (id, bypass) => drawn.set(id, { bypass: Boolean(drawn.get(id)?.bypass || bypass) });
  for (const file of config.panels) {
    const source = panelSources?.[file];
    if (typeof source !== "string") {
      errors.push(`${config.studio}: panel source apps/web/src/${file} is missing`);
      continue;
    }
    const { ids, templates, names } = scanPanelSource(source);
    for (const [id, { bypass }] of ids) if (specs.has(id)) draw(id, bypass);
    // A key the file also draws by its full id (`id: "training.outputScope"`) is that control, not
    // a second one reached through a template.
    const explicitKeys = [...ids.keys()].filter((id) => specs.has(id)).map(lastKey);
    for (const template of templates) {
      for (const entry of specs.values()) {
        const named = templateSplits(template, entry.id).some((values) => values.every(names));
        if (named && !explicitKeys.includes(lastKey(entry.id))) draw(entry.id, true);
      }
    }
  }
  for (const id of Object.keys(gates?.handRendered ?? {})) {
    if (specs.has(id)) draw(id, true);
    else errors.push(`${config.studio}: hand-rendered control "${id}" is not an option of this studio`);
  }

  const chosen = [...specs.values()].filter((entry) => drawn.has(entry.id));
  const chosenPaths = chosen.map(pathOf);
  const editorPaths = chosen.filter(isEditor).map(pathOf);
  const kept = chosen.filter((entry) => {
    const path = pathOf(entry);
    if (editorPaths.some((parent) => isInside(path, parent))) return false;
    return isEditor(entry) || !chosenPaths.some((child) => isInside(child, path));
  });

  const population = studioPopulation(config, catalog);
  const controls = [];
  for (const entry of kept) {
    const { bypass } = drawn.get(entry.id);
    const gate = gateFor(gates, entry.id);
    if (bypass && !gate) {
      errors.push(`${config.studio}: "${entry.id}" is drawn without its appliesWhen; add its studio gate to apps/web/src/help/studioControlGates.js`);
    }
    const shows = (item) => {
      if (!bypass && !exposes(entry, item, Boolean(config.trainingTargets))) return false;
      return gate ? gateShows(gates, gate, item, catalog) : true;
    };
    const exposing = population.filter(shows);
    const modelsText = gate?.modelsText;
    if (!exposing.length && !modelsText) errors.push(`${config.studio}: none of the ${config.populationName} shows "${entry.id}"; check its gate or appliesWhen`);
    controls.push({
      id: entry.id,
      entry,
      group: config.sectionOf?.(entry.id) ?? entry.ui?.group ?? "",
      bypass,
      modelsText,
      models: exposing.map(modelDisplayName).sort(byName),
      excluded: population.filter((item) => !exposing.includes(item)).map(modelDisplayName).sort(byName),
      populationSize: population.length,
    });
  }
  const selected = new Set(kept.map((entry) => entry.id));
  for (const id of Object.keys(gates?.gates ?? {})) {
    if (!selected.has(id)) errors.push(`${config.studio}: studioControlGates.js has a gate for "${id}", which the studio does not draw`);
  }
  return { controls, errors };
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
  if (control.modelsText) return control.modelsText;
  const count = control.models.length;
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

// One studio's topic text and the facts the checks need. `inputs` are those of
// selectStudioControls plus the studio's `explanations`.
export function buildStudioReference(config, inputs) {
  const { catalog, explanations } = inputs;
  const { controls, errors } = selectStudioControls(config, inputs);
  const controlIds = new Set(controls.map((control) => control.id));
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
    details: ordered,
    anchors,
    missing,
    complete: explanations?.complete === true,
    errors,
  };
}

// Every studio's reference. `schemas` maps schema file name -> parsed JSON, `panelSources` maps
// a path under apps/web/src -> source text, and `explanations` maps studio -> parsed explanations
// file (or undefined).
export function buildModelSettingsReference({ schemas, catalog, panelSources, explanations }) {
  return MODEL_SETTINGS_STUDIOS.map((config) =>
    buildStudioReference(config, { schemas, catalog, panelSources, explanations: explanations[config.studio] }),
  );
}
