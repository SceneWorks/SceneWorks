// Node-only (SW-7495): reads the inputs of the model settings reference and names its outputs, so
// the generator (apps/web/scripts/generate-model-settings-reference.mjs) and the freshness test
// (modelSettingsReference.test.js) see the same files. Never import it from app code.
import { existsSync, readFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { buildModelSettingsReference, MODEL_SETTINGS_STUDIOS } from "./modelSettingsReference.js";

const WEB_SRC = resolve(dirname(fileURLToPath(import.meta.url)), "..");
export const HELP_ROOT = resolve(WEB_SRC, "../../../docs/help");
export const EXPLANATIONS_DIR = join(HELP_ROOT, "reference/explanations");
const SCHEMA_DIR = join(WEB_SRC, "optionPanels");
const CATALOG = join(WEB_SRC, "testUtils/catalogBaseline/candidate-catalog.json");

const readJson = (file) => JSON.parse(readFileSync(file, "utf8"));

export function explanationsFile(studio) {
  return join(EXPLANATIONS_DIR, `${studio}.json`);
}

export function readModelSettingsInputs() {
  const schemas = Object.fromEntries(MODEL_SETTINGS_STUDIOS.map(({ schema }) => [schema, readJson(join(SCHEMA_DIR, schema))]));
  const explanations = Object.fromEntries(
    MODEL_SETTINGS_STUDIOS.map(({ studio }) => [studio, existsSync(explanationsFile(studio)) ? readJson(explanationsFile(studio)) : undefined]),
  );
  return { schemas, catalog: readJson(CATALOG), explanations };
}

// The references as they should be, each with `file` (absolute) and `committed` (the text on disk,
// or null when the file is missing).
export function readModelSettingsReference() {
  return buildModelSettingsReference(readModelSettingsInputs()).map((reference) => {
    const file = join(HELP_ROOT, reference.path);
    return { ...reference, file, committed: existsSync(file) ? readFileSync(file, "utf8") : null };
  });
}
