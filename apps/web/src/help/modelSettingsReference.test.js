// SW-7495 — the model settings reference topics (docs/help/reference/model-settings/) are generated
// from the option panel schemas, the studio panel sources, the native catalog fixture and
// docs/help/reference/explanations/. Fails when a committed topic is stale, when a control's model
// list cannot be worked out, when an explanations file names a control that no longer exists, or
// when a studio marked "complete" has a control without an explanation.
// Fix: edit the explanations file or studioControlGates.js, then run `npm run gen:help-reference`
// in apps/web.

import { existsSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import {
  buildStudioReference,
  describeDefault,
  gateFor,
  gateShows,
  MODEL_SETTINGS_STUDIOS,
  modelDisplayName,
  OTHER_OPTION_SURFACES,
  scanPanelSource,
  selectStudioControls,
  studioPopulation,
} from "./modelSettingsReference.js";
import { optionSurfaceFiles, readModelSettingsInputs, readModelSettingsReference, WEB_SRC } from "./modelSettingsReferenceFiles.js";
import { STUDIO_CONTROL_GATES } from "./studioControlGates.js";

const inputs = readModelSettingsInputs();
const references = readModelSettingsReference(inputs);
const REGENERATE = "stale — run `npm run gen:help-reference` in apps/web and commit the result";
const byStudio = (reference) => [reference.studio, reference];

describe("model settings reference (SW-7495)", () => {
  it("produces one topic per studio", () => {
    expect(references.map((reference) => reference.studio)).toEqual(MODEL_SETTINGS_STUDIOS.map((config) => config.studio));
    for (const reference of references) expect(reference.controls.length, reference.studio).toBeGreaterThan(0);
  });

  it.each(references.map(byStudio))("commits the current %s topic", (studio, reference) => {
    expect(reference.committed, `${reference.path} is missing — run \`npm run gen:help-reference\``).not.toBeNull();
    expect(reference.committed === reference.text, `docs/help/${reference.path} is ${REGENERATE}`).toBe(true);
  });

  it.each(references.map(byStudio))("works out every %s control and explanation key", (studio, reference) => {
    expect(reference.errors).toEqual([]);
  });

  it.each(references.filter((reference) => reference.complete).map(byStudio))(
    "explains every %s control (studio marked complete)",
    (studio, reference) => {
      expect(reference.missing, `add these to docs/help/reference/explanations/${studio}.json`).toEqual([]);
    },
  );

  it("marks Image, Document and Character complete", () => {
    const complete = references.filter((reference) => reference.complete).map((reference) => reference.studio);
    expect(complete).toEqual(expect.arrayContaining(["image", "document", "character"]));
  });

  // Every file that draws generated options is a studio panel or a named other surface, so a new
  // panel cannot add controls the reference never sees.
  it("assigns every file that draws generated options", () => {
    const studioPanels = MODEL_SETTINGS_STUDIOS.flatMap((config) => config.panels);
    const claimed = new Set([...studioPanels, ...Object.keys(OTHER_OPTION_SURFACES)]);
    const drawing = optionSurfaceFiles();
    expect(drawing.filter((file) => !claimed.has(file)), "add to a studio's `panels` or to OTHER_OPTION_SURFACES").toEqual([]);
    expect([...claimed].filter((file) => !drawing.includes(file)), "listed but draws no generated option").toEqual([]);
    for (const file of claimed) expect(existsSync(join(WEB_SRC, file)), file).toBe(true);
  });

  // A control drawn without its appliesWhen (`skipPredicate`, GeneratedOptionControl, a hand-built
  // field) shows for exactly the models the studio's own gate admits.
  it.each(references.filter((reference) => STUDIO_CONTROL_GATES[reference.studio]).map(byStudio))(
    "lists %s models by the studio gate for controls drawn without appliesWhen",
    (studio, reference) => {
      const config = MODEL_SETTINGS_STUDIOS.find((entry) => entry.studio === studio);
      const gates = STUDIO_CONTROL_GATES[studio];
      const population = studioPopulation(config, inputs.catalog);
      const bypassed = reference.details.filter((control) => control.bypass);
      expect(bypassed.length).toBeGreaterThan(0);
      for (const control of bypassed) {
        const gate = gateFor(gates, control.id);
        expect(gate, `${control.id} has no gate`).toBeTypeOf("function");
        if (gate.modelsText) {
          expect(reference.text).toContain(gate.modelsText);
          continue;
        }
        const expected = population.filter((model) => gateShows(gates, gate, model, inputs.catalog)).map(modelDisplayName);
        expect([...control.models].sort(), control.id).toEqual([...expected].sort());
      }
    },
  );

  // Gates restate the studio's own visibility rules, so check them against the studio's behaviour
  // on real catalog models: VideoStudio hides clip strength for MiniMax-H3 (keyed on the model id)
  // and the style axis for a promptless (image-conditioned) model.
  it("hides Video clip strength for MiniMax-H3 and Appearance for promptless models, as the studio does", () => {
    const gates = STUDIO_CONTROL_GATES.video;
    const model = (id) => inputs.catalog.models.find((entry) => entry.id === id);
    const clip = gateFor(gates, "advanced.videoConditioningStrength");
    const rightClip = gateFor(gates, "advanced.bridgeRightVideoConditioningStrength");
    for (const id of ["minimax_h3", "minimax_h3_ref"]) {
      expect(clip(model(id), { mode: "extend_clip" }), id).toBe(false);
      expect(rightClip(model(id), { mode: "video_bridge" }), id).toBe(false);
    }
    expect(clip(model("ltx_2_3"), { mode: "extend_clip" })).toBe(true);
    expect(rightClip(model("ltx_2_3"), { mode: "video_bridge" })).toBe(true);
    const appearance = gateFor(gates, "advanced.appearance");
    expect(appearance({ ...model("ltx_2_3"), id: "image_conditioned_video", promptless: true }, {})).toBe(false);
    expect(appearance(model("ltx_2_3"), {})).toBe(true);
  });
});

// The selection and rendering rules, on a small synthetic schema, catalog and panel source.
describe("model settings reference rules", () => {
  const config = {
    studio: "image",
    topicId: "image-model-settings",
    title: "Image Studio model settings",
    pageTopic: "image-studio",
    pageName: "Image Studio",
    subject: "Image Studio setting",
    populationName: "Image Studio models",
    schemas: ["test.json"],
    lists: ["shared", "image"],
    panels: ["Panel.jsx"],
    groups: { sampling: "Sampling" },
    otherGroup: "Editors",
    population: (model) => model.type === "image",
    keywords: ["test"],
    order: 1,
  };
  const schema = {
    customRenderers: ["poseEditor"],
    shared: [
      { id: "advanced.steps", shape: "integer", default: { model: "defaults.steps" }, ui: { label: "Steps", renderer: "number", group: "sampling", min: "1", max: "50" } },
      { id: "advanced.notDrawn", shape: "number", ui: { label: "Not drawn", renderer: "number", group: "sampling" } },
    ],
    image: [
      { id: "image.seed", shape: "integer", ui: { label: "Seed", renderer: "number", group: "sampling" } },
      { id: "image.projectId", shape: "text", intent: "context", ui: { label: "Project id", renderer: "text" } },
      { id: "advanced.poses", shape: { list: "Pose" }, appliesWhen: { modelField: "ui.poseLibrary" }, ui: { label: "Poses", renderer: "poseEditor" } },
      { id: "advanced.poses[].face", shape: "text", ui: { label: "face", renderer: "text" } },
      { id: "advanced.mode", shape: { oneOf: "fast | slow" }, default: { literal: "\"fast\"" }, appliesWhen: { family: "a" }, ui: { label: "Sampler", renderer: "select", group: "sampling" } },
      { id: "advanced.altSampler", shape: "text", appliesWhen: { family: "b" }, ui: { label: "Sampler", renderer: "select", group: "sampling" } },
      { id: "advanced.box", shape: "object", ui: { label: "box", renderer: "text" } },
      { id: "advanced.box.width", shape: "number", ui: { label: "width", renderer: "number" } },
      { id: "advanced.box.height", shape: "number", ui: { label: "height", renderer: "number" } },
      { id: "advanced.box.depth", shape: "number", ui: { label: "depth", renderer: "number" } },
      { id: "image.batchId", shape: "text", intent: "context", ui: { label: "Batch id", renderer: "text" } },
    ],
  };
  const source = `
    const items = [
      { id: "advanced.steps", skipPredicate: true, binding: {} },
      { id: "image.seed", binding: {} },
      { id: "image.projectId", binding: {} },
      { id: "advanced.mode", visible: open, binding: {} },
      { id: "advanced.altSampler", binding: {} },
      { id: "not.an.option", binding: {} },
    ];
    const poses = IMAGE_OPTION_REGISTRY.require("advanced.poses");
    const face = IMAGE_OPTION_REGISTRY.require("advanced.poses[].face");
    const field = (key) => IMAGE_OPTION_REGISTRY.byId(\`advanced.box.\${key}\`);
    const box = ["width", "height"].map(field);
  `;
  const catalog = {
    models: [
      { id: "m1", name: "Model One", type: "image", family: "a", ui: { poseLibrary: true } },
      { id: "m2", name: "Model Two", type: "image", family: "a" },
      { id: "m3", name: "Model Three", type: "image", family: "b" },
      { id: "v1", name: "Video", type: "video", family: "b" },
    ],
  };
  const everyModel = () => true;
  const gates = {
    envs: [{ mode: "x" }, { mode: "y" }],
    gates: {
      "advanced.steps": everyModel,
      "advanced.poses": (model) => Boolean(model.ui?.poseLibrary),
      "advanced.box.width": (model, env) => env.mode === "y" && model.id !== "m2",
      "advanced.box.height": everyModel,
    },
  };
  const inputsFor = (extra = {}) => ({ schemas: { "test.json": schema }, catalog, panelSources: { "Panel.jsx": source }, gates, ...extra });

  it("reads item ids, skipPredicate, registry lookups and templates from panel source", () => {
    const { ids, templates } = scanPanelSource(source);
    expect(ids.get("advanced.steps")).toEqual({ bypass: true });
    expect(ids.get("advanced.mode")).toEqual({ bypass: false });
    expect(ids.get("advanced.poses")).toEqual({ bypass: true });
    expect(templates).toEqual(["advanced.box.${key}"]);
  });

  it("selects the drawn controls, context entries included: no non-options, editor internals, unnamed template fields or undrawn entries", () => {
    const { controls, errors } = selectStudioControls(config, inputsFor());
    expect(errors).toEqual([]);
    expect(controls.map((control) => control.id)).toEqual([
      "advanced.steps",
      "image.seed",
      "image.projectId",
      "advanced.poses",
      "advanced.mode",
      "advanced.altSampler",
      "advanced.box.width",
      "advanced.box.height",
    ]);
  });

  it("lists models by appliesWhen when drawn through it, by the studio gate when not", () => {
    const { controls } = selectStudioControls(config, inputsFor());
    const models = Object.fromEntries(controls.map((control) => [control.id, control.models]));
    expect(models["advanced.mode"]).toEqual(["Model One", "Model Two"]);
    expect(models["advanced.poses"]).toEqual(["Model One"]);
    expect(models["advanced.box.width"]).toEqual(["Model One", "Model Three"]);
    const reference = buildStudioReference(config, { ...inputsFor(), explanations: undefined });
    expect(reference.text).toContain("- **Models:** all 3 Image Studio models.");
    expect(reference.text).toContain("- **Models:** 1 of 3: Model One.");
    expect(reference.text).toContain("- **Models:** 2 of 3, all except Model Three.");
  });

  it("refuses a bypassed control without a gate, a gate for an undrawn control, and a control no model shows", () => {
    const { "advanced.poses": _poses, ...rest } = gates.gates;
    const missing = selectStudioControls(config, inputsFor({ gates: { ...gates, gates: { ...rest, "advanced.notDrawn": everyModel } } }));
    expect(missing.errors).toEqual([
      'image: "advanced.poses" is drawn without its appliesWhen; add its studio gate to apps/web/src/help/studioControlGates.js',
      'image: studioControlGates.js has a gate for "advanced.notDrawn", which the studio does not draw',
    ]);
    const matched = selectStudioControls(config, inputsFor({ gates: { ...gates, gates: rest, match: (id) => (id.startsWith("advanced.pos") ? everyModel : undefined) } }));
    expect(matched.errors).toEqual([]);
    expect(matched.controls.find((control) => control.id === "advanced.poses").models).toEqual(["Model One", "Model Three", "Model Two"]);
    const nobody = selectStudioControls(config, inputsFor({ gates: { ...gates, gates: { ...gates.gates, "advanced.poses": () => false } } }));
    expect(nobody.errors).toEqual(['image: none of the Image Studio models shows "advanced.poses"; check its gate or appliesWhen']);
  });

  it("states defaults, ranges and choices, and keeps headings unique", () => {
    const reference = buildStudioReference(config, { ...inputsFor(), explanations: { controls: { "advanced.altSampler": { heading: "Sampler (B)", text: "B's sampler." } } } });
    expect(reference.text).toContain("- **Range:** 1 to 50");
    expect(reference.text).toContain("- **Choices:** `fast`, `slow`");
    expect(reference.text).toContain("### Sampler\n");
    expect(reference.text).toContain("### Sampler (B)\n\nB's sampler.");
    expect(reference.anchors["advanced.altSampler"]).toBe("sampler-b");
    const clash = buildStudioReference(config, { ...inputsFor(), explanations: undefined });
    expect(clash.anchors["advanced.mode"]).toBe("sampler-advancedmode");
    expect(describeDefault({ literal: "\"m2\"" }, new Map([["m2", "Model Two"]]))).toBe("Model Two (`m2`)");
  });

  it("reports missing explanations and explanations for unknown controls", () => {
    const reference = buildStudioReference(config, {
      ...inputsFor(),
      explanations: { complete: true, controls: { "advanced.steps": "How many steps.", "advanced.gone": "Old." } },
    });
    expect(reference.complete).toBe(true);
    expect(reference.missing).toEqual(["image.seed", "image.projectId", "advanced.poses", "advanced.mode", "advanced.altSampler", "advanced.box.width", "advanced.box.height"]);
    expect(reference.errors).toHaveLength(1);
    expect(reference.errors[0]).toContain('"advanced.gone" is not one of the Image Studio controls');
  });
});
