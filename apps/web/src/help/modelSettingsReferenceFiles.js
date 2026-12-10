// Node-only (SW-7495): reads the inputs of the model settings reference and names its outputs, so
// the generator (apps/web/scripts/generate-model-settings-reference.mjs) and the freshness test
// (modelSettingsReference.test.js) see the same files. Never import it from app code.
import { existsSync, readdirSync, readFileSync } from "node:fs";
import { dirname, join, relative, resolve, sep } from "node:path";
import { fileURLToPath } from "node:url";
import { buildModelSettingsReference, drawsGeneratedOptions, MODEL_SETTINGS_STUDIOS } from "./modelSettingsReference.js";

export const WEB_SRC = resolve(dirname(fileURLToPath(import.meta.url)), "..");
export const HELP_ROOT = resolve(WEB_SRC, "../../../docs/help");
export const EXPLANATIONS_DIR = join(HELP_ROOT, "reference/explanations");
const SCHEMA_DIR = join(WEB_SRC, "optionPanels");
const CATALOG = join(WEB_SRC, "testUtils/catalogBaseline/candidate-catalog.json");

const readJson = (file) => JSON.parse(readFileSync(file, "utf8"));

export function explanationsFile(studio) {
  return join(EXPLANATIONS_DIR, `${studio}.json`);
}

export function readModelSettingsInputs() {
  const schemaFiles = [...new Set(MODEL_SETTINGS_STUDIOS.flatMap((config) => config.schemas))];
  const schemas = Object.fromEntries(schemaFiles.map((file) => [file, readJson(join(SCHEMA_DIR, file))]));
  const panelFiles = [...new Set(MODEL_SETTINGS_STUDIOS.flatMap((config) => config.panels))];
  const panelSources = Object.fromEntries(
    panelFiles.filter((file) => existsSync(join(WEB_SRC, file))).map((file) => [file, readFileSync(join(WEB_SRC, file), "utf8")]),
  );
  const explanations = Object.fromEntries(
    MODEL_SETTINGS_STUDIOS.map(({ studio }) => [studio, existsSync(explanationsFile(studio)) ? readJson(explanationsFile(studio)) : undefined]),
  );
  return { schemas, catalog: readJson(CATALOG), panelSources, explanations };
}

// The references as they should be, each with `file` (absolute) and `committed` (the text on disk,
// or null when the file is missing).
export function readModelSettingsReference(inputs = readModelSettingsInputs()) {
  return buildModelSettingsReference(inputs).map((reference) => {
    const file = join(HELP_ROOT, reference.path);
    return { ...reference, file, committed: existsSync(file) ? readFileSync(file, "utf8") : null };
  });
}

// App source files (paths under apps/web/src, `/`-separated) that draw generated options,
// leaving out the option panel engine itself, tests and test utilities.
export function optionSurfaceFiles(dir = WEB_SRC, out = []) {
  for (const name of readdirSync(dir, { withFileTypes: true })) {
    const path = join(dir, name.name);
    const rel = relative(WEB_SRC, path).split(sep).join("/");
    if (name.isDirectory()) {
      if (!["optionPanels", "testUtils", "help"].includes(rel)) optionSurfaceFiles(path, out);
    } else if (/\.(jsx?|mjs)$/.test(name.name) && !/\.test\./.test(name.name) && !/testSupport/.test(name.name)) {
      if (drawsGeneratedOptions(readFileSync(path, "utf8"))) out.push(rel);
    }
  }
  return out.sort();
}
