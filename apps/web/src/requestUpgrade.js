import metadata from "./optionUpgradeMetadata.json";

// Aliases are generated from the Rust OptionSpec registry. This adapter only copies carriers;
// it never resolves defaults or makes model/route availability decisions.
export class UpgradeError extends Error {
  constructor(code, field, message) {
    super(`${field}: ${message}`);
    this.code = code;
    this.field = field;
  }
}
const object = (value) => value !== null && typeof value === "object" && !Array.isArray(value);
function version(value, key, supported, path) {
  if (!Object.hasOwn(value, key)) return;
  const actual = value[key];
  if (!Number.isSafeInteger(actual) || actual < 0) throw new UpgradeError("InvalidSchemaVersion", `${path}${key}`, "Expected a positive integer schema version");
  if (actual === 0 || actual > supported) throw new UpgradeError("UnsupportedSchemaVersion", `${path}${key}`, `Schema version ${actual} is unsupported; this reader supports through ${supported}`);
}
function equal(left, right) {
  if (left === right) return true;
  if (Array.isArray(left) && Array.isArray(right)) return left.length === right.length && left.every((v, i) => equal(v, right[i]));
  return object(left) && object(right) && Object.keys(left).length === Object.keys(right).length && Object.keys(left).every((k) => Object.hasOwn(right, k) && equal(left[k], right[k]));
}
function aliasNumber(value) {
  if (typeof value === "string") {
    const text = value.trim();
    if (!/^[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?$/.test(text)) return null;
    value = Number(text);
  }
  return typeof value === "number" && Number.isFinite(value) && Math.abs(value) <= Number.MAX_SAFE_INTEGER
    ? value : null;
}
function aliasesEqual(left, right, rule) {
  if (equal(left, right)) return true;
  if (!rule.numeric) return false;
  const leftNumber = aliasNumber(left);
  return leftNumber !== null && leftNumber === aliasNumber(right);
}
function aliases(value, location, path, interleave) {
  for (const rule of metadata.aliases.filter((rule) => rule.location === location)) {
    if (interleave && location === "advanced" && metadata.interleaveIndependentAdvancedKeys.includes(rule.key)) continue;
    const names = [rule.key, ...rule.aliases].filter((key) => Object.hasOwn(value, key));
    if (!names.length) continue;
    if (names.some((name) => !aliasesEqual(value[name], value[names[0]], rule))) throw new UpgradeError("ConflictingAliases", `${path}${rule.key}`, `${names.join(" and ")} contain different authored values`);
    value[rule.key] = value[names[0]];
    if (location.startsWith("advanced.")) {
      for (const alias of rule.aliases) delete value[alias];
    }
  }
}
function advancedAliases(value, path, interleave) {
  aliases(value, "advanced", path, interleave);
  for (const [key, child] of Object.entries(value)) {
    if (object(child)) aliases(child, `advanced.${key}`, `${path}${key}.`, interleave);
  }
}
function walk(value, path = "", depth = 0, interleave = false) {
  if (depth > 64) throw new UpgradeError("CarrierTooDeep", path, "Option carrier exceeds 64 nested levels");
  if (Array.isArray(value)) { value.forEach((v, i) => walk(v, `${path}${i}.`, depth + 1, interleave)); return; }
  if (!object(value)) return;
  version(value, "optionsSchemaVersion", metadata.optionsSchemaVersion, path);
  if (Object.hasOwn(value, "planVersion") && Object.hasOwn(value, "target") && Object.hasOwn(value, "dataset")) {
    version(value, "planVersion", 1, path);
    version(value, "schemaVersion", 1, path);
  }
  for (const [key, child] of Object.entries(value)) {
    const childPath = `${path}${key}.`;
    if (Object.hasOwn(metadata.recipeVersions, key) && object(child)) {
      if (!Object.hasOwn(child, "version")) throw new UpgradeError("MissingRecipeVersion", `${childPath}version`, `${key} requires an explicit recipe version`);
      version(child, "version", metadata.recipeVersions[key], childPath);
    } else if (["advanced", "rawAdapterSettings"].includes(key)) {
      if (object(child)) advancedAliases(child, childPath, interleave);
      walk(child, childPath, depth + 1, interleave);
    } else if (key === "payload") {
      if (object(child)) aliases(child, "image", childPath, interleave);
      walk(child, childPath, depth + 1, interleave);
    } else if (["plan", "normalizedSettings", "settings", "recipe", "config", "model", "shots", "scenes", "segments", "generationSet"].includes(key)) walk(child, childPath, depth + 1, interleave);
  }
}
export function upgradeCarrier(input, carrier = "request") {
  if (!object(input)) throw new UpgradeError("InvalidCarrier", "", "Expected an object");
  const versions = { filmPlan: 3, compiledFilmPlan: 7, trainingPlan: 1, shareEnvelope: 2 };
  if (versions[carrier]) version(input, "schemaVersion", versions[carrier], "");
  const result = JSON.parse(JSON.stringify(input));
  const interleave = carrier === "interleaveRequest" || carrier === "interleaveJob";
  if (["request", "interleaveRequest", "job", "interleaveJob"].includes(carrier)) aliases(result, "image", "", interleave);
  if (carrier === "studioSettings") advancedAliases(result, "", interleave);
  walk(result, "", 0, interleave);
  return result;
}
