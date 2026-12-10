// SW-7495 — the model settings reference topics (docs/help/reference/model-settings/) are generated
// from the option panel schemas, the native catalog fixture and docs/help/reference/explanations/.
// Fails when a committed topic is stale, when an explanations file names a control that no longer
// exists, or when a studio marked "complete" has a control without an explanation.
// Fix: edit the explanations file, then run `npm run gen:help-reference` in apps/web.

import { describe, expect, it } from "vitest";
import { buildStudioReference, describeDefault, MODEL_SETTINGS_STUDIOS, selectStudioControls } from "./modelSettingsReference.js";
import { readModelSettingsReference } from "./modelSettingsReferenceFiles.js";

const references = readModelSettingsReference();
const REGENERATE = "stale — run `npm run gen:help-reference` in apps/web and commit the result";

describe("model settings reference (SW-7495)", () => {
  it("produces one topic per studio", () => {
    expect(references.map((reference) => reference.studio)).toEqual(MODEL_SETTINGS_STUDIOS.map((config) => config.studio));
    for (const reference of references) expect(reference.controls.length, reference.studio).toBeGreaterThan(0);
  });

  it.each(references.map((reference) => [reference.studio, reference]))("commits the current %s topic", (studio, reference) => {
    expect(reference.committed, `${reference.path} is missing — run \`npm run gen:help-reference\``).not.toBeNull();
    expect(reference.committed === reference.text, `docs/help/${reference.path} is ${REGENERATE}`).toBe(true);
  });

  it.each(references.map((reference) => [reference.studio, reference]))("has a well-formed %s explanations file", (studio, reference) => {
    expect(reference.errors).toEqual([]);
  });

  it.each(references.filter((reference) => reference.complete).map((reference) => [reference.studio, reference]))(
    "explains every %s control (studio marked complete)",
    (studio, reference) => {
      expect(reference.missing, `add these to docs/help/reference/explanations/${studio}.json`).toEqual([]);
    },
  );

  it("marks Image, Document and Character complete", () => {
    const complete = references.filter((reference) => reference.complete).map((reference) => reference.studio);
    expect(complete).toEqual(expect.arrayContaining(["image", "document", "character"]));
  });
});

// The selection and rendering rules, on a small synthetic schema and catalog.
describe("model settings reference rules", () => {
  const config = {
    studio: "image",
    topicId: "image-model-settings",
    title: "Image Studio model settings",
    pageTopic: "image-studio",
    pageName: "Image Studio",
    subject: "Image Studio setting",
    populationName: "Image Studio models",
    schema: "test.json",
    lists: ["shared", "image"],
    groups: { sampling: "Sampling" },
    otherGroup: "Editors",
    select: "placed",
    population: (model) => model.type === "image",
    keywords: ["test"],
    order: 1,
  };
  const schema = {
    customRenderers: ["poseEditor"],
    shared: [
      { id: "advanced.steps", shape: "integer", default: { model: "defaults.steps" }, ui: { label: "Steps", renderer: "number", group: "sampling", min: "1", max: "50" } },
      { id: "advanced.videoOnly", shape: "number", appliesWhen: { modality: "video" }, ui: { label: "Video only", renderer: "number", group: "sampling" } },
      { id: "advanced.otherTab", shape: "number", ui: { label: "Other tab", renderer: "number", group: "document" } },
    ],
    image: [
      { id: "image.seed", shape: "integer", ui: { label: "Seed", renderer: "number", group: "sampling" } },
      { id: "image.projectId", shape: "text", intent: "context", ui: { label: "Project id", renderer: "text", group: "sampling" } },
      { id: "image.wireOnly", shape: "number", ui: { label: "wireOnly", renderer: "number" } },
      { id: "advanced.poses", shape: { list: "Pose" }, appliesWhen: { modelField: "ui.poseLibrary" }, ui: { label: "Poses", renderer: "poseEditor" } },
      { id: "advanced.poses[].face", shape: "text", ui: { label: "face", renderer: "text" } },
      { id: "advanced.mode", shape: { oneOf: "fast | slow" }, default: { literal: "\"fast\"" }, appliesWhen: { family: "a" }, ui: { label: "Sampler", renderer: "select", group: "sampling" } },
      { id: "advanced.altSampler", shape: "text", appliesWhen: { family: "b" }, ui: { label: "Sampler", renderer: "select", group: "sampling" } },
    ],
  };
  const catalog = {
    models: [
      { id: "m1", name: "Model One", type: "image", family: "a", ui: { poseLibrary: true } },
      { id: "m2", name: "Model Two", type: "image", family: "a" },
      { id: "m3", name: "Model Three", type: "image", family: "b" },
      { id: "v1", name: "Video", type: "video", family: "b" },
    ],
  };

  it("selects placed, settable controls and drops context, wire-only, nested and other-studio entries", () => {
    const ids = selectStudioControls(config, schema, catalog).map((control) => control.id);
    expect(ids).toEqual(["advanced.steps", "image.seed", "advanced.poses", "advanced.mode", "advanced.altSampler"]);
  });

  it("lists the models that expose each control, naming the shorter side", () => {
    const reference = buildStudioReference(config, { schema, catalog, explanations: undefined });
    expect(reference.text).toContain("- **Models:** all 3 Image Studio models.");
    expect(reference.text).toContain("- **Models:** 1 of 3: Model One.");
    expect(reference.text).toContain("- **Models:** 2 of 3, all except Model Three.");
  });

  it("states defaults, ranges and choices, and keeps headings unique", () => {
    const reference = buildStudioReference(config, { schema, catalog, explanations: { controls: { "advanced.altSampler": { heading: "Sampler (B)", text: "B's sampler." } } } });
    expect(reference.text).toContain("- **Range:** 1 to 50");
    expect(reference.text).toContain("- **Choices:** `fast`, `slow`");
    expect(reference.text).toContain("### Sampler\n");
    expect(reference.text).toContain("### Sampler (B)\n\nB's sampler.");
    expect(reference.anchors["advanced.altSampler"]).toBe("sampler-b");
    const clash = buildStudioReference(config, { schema, catalog, explanations: undefined });
    expect(clash.anchors["advanced.mode"]).toBe("sampler-advancedmode");
    expect(describeDefault({ literal: "\"m2\"" }, new Map([["m2", "Model Two"]]))).toBe("Model Two (`m2`)");
  });

  it("reports missing explanations and explanations for unknown controls", () => {
    const reference = buildStudioReference(config, {
      schema,
      catalog,
      explanations: { complete: true, controls: { "advanced.steps": "How many steps.", "advanced.gone": "Old." } },
    });
    expect(reference.complete).toBe(true);
    expect(reference.missing).toEqual(["image.seed", "advanced.poses", "advanced.mode", "advanced.altSampler"]);
    expect(reference.errors).toHaveLength(1);
    expect(reference.errors[0]).toContain('"advanced.gone" is not one of the Image Studio controls');
  });
});
