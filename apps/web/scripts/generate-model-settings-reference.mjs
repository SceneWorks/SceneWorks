// Regenerate the model settings reference help topics (SW-7495). Run via
// `npm run gen:help-reference` (from apps/web) after changing an option panel schema, the native
// catalog fixture or an explanations file. Writes docs/help/reference/model-settings/<studio>.md
// from:
//   1. apps/web/src/optionPanels/*PanelSchema.json (the controls, defaults, ranges and choices)
//   2. apps/web/src/testUtils/catalogBaseline/candidate-catalog.json (which models expose each)
//   3. docs/help/reference/explanations/<studio>.json (the hand-written explanations)
// See docs/help/README.md, "Model settings reference".
import { mkdirSync, writeFileSync } from "node:fs";
import { dirname } from "node:path";
import { readModelSettingsReference } from "../src/help/modelSettingsReferenceFiles.js";

let failed = false;
for (const reference of readModelSettingsReference()) {
  mkdirSync(dirname(reference.file), { recursive: true });
  if (reference.committed !== reference.text) writeFileSync(reference.file, reference.text, "utf8");
  const explained = reference.controls.length - reference.missing.length;
  console.log(
    `${reference.studio}: ${reference.controls.length} controls, ${explained} explained` +
      `${reference.complete ? " (complete)" : ""} -> ${reference.file}`,
  );
  for (const error of reference.errors) {
    console.error(`  error: ${error}`);
    failed = true;
  }
  if (reference.complete && reference.missing.length) {
    console.error(`  error: ${reference.studio} is marked complete but has no explanation for: ${reference.missing.join(", ")}`);
    failed = true;
  }
}
if (failed) process.exitCode = 1;
