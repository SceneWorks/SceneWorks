// Declared side-effect and exclusion engine driven by `OptionSpec.effects`.
// Replaces duplicated ad-hoc mutual-exclusion handlers with one declarative runner.

/**
 * Checks whether an effect's `when` trigger matches a candidate option value.
 */
export function effectTriggerMatches(when, value) {
  if (!when) return false;
  switch (when) {
    case "enabled":
    case "true":
      return value === true;
    case "nonNative":
      return Boolean(value) && value !== "native";
    case "present":
      return value !== undefined && value !== null && value !== "" && value !== false;
    case "DMD":
      return Boolean(value) && value !== "off";
    case "CFG off":
      return value === "cfg_off" || value === true;
    case "0":
      return value === 0 || value === "0";
    default:
      return String(value) === when;
  }
}

/**
 * Computes active effects emitted by a set of OptionSpecs for the current state values.
 * Returns `{ excluded: Map<targetId, Effect[]>, overrides: Map<targetId, Effect[]> }`.
 */
export function evaluateActiveEffects(specs, values = {}) {
  const excluded = new Map();
  const overrides = new Map();

  for (const spec of specs) {
    if (!spec?.effects?.length) continue;
    const value = values[spec.id];
    for (const effect of spec.effects) {
      if (!effectTriggerMatches(effect.when, value)) continue;
      if (effect.action === "exclude" || effect.action === "disable" || effect.action === "clear") {
        const list = excluded.get(effect.target) ?? [];
        list.push({ source: spec.id, ...effect });
        excluded.set(effect.target, list);
      } else if (effect.action.startsWith("override")) {
        const list = overrides.get(effect.target) ?? [];
        list.push({ source: spec.id, ...effect });
        overrides.set(effect.target, list);
      }
    }
  }

  return { excluded, overrides };
}

/**
 * Applies a state change to `spec` and executes all matching declared side effects
 * (`clear`, `selectNative`, `exclude`) via the caller's `setters` map (`{ [optionId]: fn }`).
 */
export function applyOptionEffects(spec, nextValue, setters = {}) {
  if (!spec?.effects?.length) return [];
  const applied = [];
  for (const effect of spec.effects) {
    if (!effectTriggerMatches(effect.when, nextValue)) continue;
    const targetSetter = setters[effect.target];
    if (effect.action === "clear" && typeof targetSetter === "function") {
      targetSetter(false);
      applied.push(effect);
    } else if (effect.action === "selectNative" && typeof targetSetter === "function") {
      targetSetter("native");
      applied.push(effect);
    } else if (effect.action === "exclude" && typeof targetSetter === "function") {
      targetSetter(false);
      applied.push(effect);
    }
  }
  return applied;
}

/**
 * Returns true if any active option in `specs` declares an `exclude` or `disable` effect
 * targeting `targetId` (matching either exact id or parent prefix, e.g. `image.hiresFix`
 * matches `image.hiresFix.enabled`).
 */
export function isTargetExcluded(specs, values, targetId) {
  const { excluded } = evaluateActiveEffects(specs, values);
  if (excluded.has(targetId)) return true;
  for (const key of excluded.keys()) {
    if (targetId.startsWith(`${key}.`)) return true;
  }
  return false;
}
