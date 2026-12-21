// Pure predicate, default-rule, and emit-rule evaluator matching `crates/sceneworks-options`.
// Zero model-id literals or backend gating tables: evaluates strictly against `OptionContext`
// (`{ operation, model, features, target }`).

export function readField(root, path) {
  if (!root || typeof root !== "object" || !path) return undefined;
  let current = root;
  for (const key of path.split(".")) {
    if (current == null || typeof current !== "object" || !(key in current)) {
      return undefined;
    }
    current = current[key];
  }
  return current;
}

export function isEnabledValue(value) {
  if (value == null || value === false) return false;
  if (Array.isArray(value)) return value.length > 0;
  if (typeof value === "string") return value.length > 0;
  if (typeof value === "object") return Object.keys(value).length > 0;
  return true;
}

// Imported checkpoints keep the import spelling of a family (`moss-image` for `moss_image`).
function sameFamily(left, right) {
  const spelled = (name) => (typeof name === "string" ? name.replaceAll("-", "_") : name);
  return left === right || spelled(left) === spelled(right);
}

/**
 * Evaluates a serialized `sceneworks_options::Predicate` against an `OptionContext`.
 * Mirrors `Predicate::matches` in `crates/sceneworks-options/src/lib.rs`.
 */
export function evaluatePredicate(predicate, ctx = {}) {
  if (predicate == null || predicate === "always") return true;
  if (typeof predicate !== "object") return false;

  const model = ctx.model ?? {};
  const features = ctx.features ?? model?.features ?? {};
  const target = ctx.target ?? {};
  const operation = ctx.operation ?? "";

  if ("operation" in predicate) return operation === predicate.operation;
  if ("modality" in predicate) return model?.type === predicate.modality;
  if ("family" in predicate) return sameFamily(model?.family, predicate.family);
  if ("capability" in predicate) {
    return Array.isArray(model?.capabilities) && model.capabilities.includes(predicate.capability);
  }
  if ("adapter" in predicate) return model?.adapter === predicate.adapter;
  if ("generator" in predicate) return readField(features, "id") === predicate.generator;
  if ("modelId" in predicate) return model?.id === predicate.modelId;
  if ("modelField" in predicate) return isEnabledValue(readField(model, predicate.modelField));
  if ("modelNotFalse" in predicate) return readField(model, predicate.modelNotFalse) !== false;
  if ("modelContains" in predicate) {
    const [path, expected] = predicate.modelContains;
    const list = readField(model, path);
    return Array.isArray(list) && list.includes(expected);
  }
  if ("not" in predicate) return !evaluatePredicate(predicate.not, ctx);
  if ("feature" in predicate) {
    const key = predicate.feature;
    if (Array.isArray(features)) return features.includes(key);
    const value = readField(features, key);
    return isEnabledValue(value !== undefined ? value : readField(model?.features, key));
  }
  if ("trainingTarget" in predicate) return isEnabledValue(readField(target, predicate.trainingTarget));
  if ("trainingKernel" in predicate) return target?.kernel === predicate.trainingKernel;
  if ("trainingId" in predicate) return target?.id === predicate.trainingId;
  if ("any" in predicate) return predicate.any.some((item) => evaluatePredicate(item, ctx));
  if ("all" in predicate) return predicate.all.every((item) => evaluatePredicate(item, ctx));

  return false;
}

/**
 * Resolves a serialized `sceneworks_options::DefaultRule` against `OptionContext`.
 */
export function resolveDefaultRule(rule, ctx = {}) {
  if (rule == null || rule === "absent" || rule === "required") return undefined;
  if (typeof rule !== "object") return undefined;
  if ("literal" in rule) {
    try {
      return JSON.parse(rule.literal);
    } catch {
      return rule.literal;
    }
  }
  if ("model" in rule) return readField(ctx.model, rule.model);
  if ("target" in rule) return readField(ctx.target, rule.target);
  return undefined;
}

/**
 * Determines whether a control's current value should be emitted on the wire,
 * preserving `ui.emitWhenDefault` vs omit-when-default semantics.
 */
export function shouldEmitOptionValue(spec, value, ctx = {}) {
  if (value === undefined || value === null || value === "") return false;
  if (spec?.ui?.emitWhenDefault) return true;
  const resolvedDefault = resolveDefaultRule(spec?.default, ctx);
  if (resolvedDefault === undefined) return true;
  return JSON.stringify(value) !== JSON.stringify(resolvedDefault);
}

/**
 * Builds an `OptionContext` from a projected `ModelSpec` and current studio mode/operation.
 */
export function buildOptionContext({ operation = "", model = null, features = null, target = null } = {}) {
  return {
    operation,
    model: model ?? {},
    features: features ?? model?.features ?? {},
    target: target ?? {},
  };
}
