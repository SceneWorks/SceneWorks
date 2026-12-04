// Domain-scoped OptionSpec registry helper. Accepts one or more option arrays from
// `optionPanelSchema.json` / `imagePanelSchema.json` and hydrates omitted default fields
// (`location`, `key`, `intent`) losslessly.
import { evaluatePredicate } from "./predicates.js";

function hydrateSpec(raw) {
  const dot = raw.id.lastIndexOf(".");
  const location = raw.location ?? (dot > 0 ? raw.id.slice(0, dot) : "");
  const key = raw.key ?? (dot > 0 ? raw.id.slice(dot + 1) : raw.id);
  const intent = raw.intent ?? "whatToMake";
  return {
    ...raw,
    location,
    key,
    intent,
  };
}

export function createOptionRegistry(optionLists, { schemaVersion = 1, customRenderers = [] } = {}) {
  const byIdMap = new Map();
  const byGroupMap = new Map();
  const allList = [];

  for (const list of optionLists) {
    if (!Array.isArray(list)) continue;
    for (const raw of list) {
      if (byIdMap.has(raw.id)) continue;
      const spec = hydrateSpec(raw);
      byIdMap.set(spec.id, spec);
      allList.push(spec);
      const group = spec.ui?.group;
      if (group) {
        const bucket = byGroupMap.get(group) ?? [];
        bucket.push(spec);
        byGroupMap.set(group, bucket);
      }
    }
  }

  return Object.freeze({
    schemaVersion,
    customRenderers: Object.freeze([...customRenderers]),
    byId(id) {
      return byIdMap.get(id) ?? null;
    },
    require(id) {
      const spec = byIdMap.get(id);
      if (!spec) throw new Error(`Unknown OptionSpec id "${id}" in panel registry`);
      return spec;
    },
    byGroup(group) {
      return byGroupMap.get(group) ?? [];
    },
    all() {
      return allList;
    },
    specsForIds(ids) {
      return ids.map((id) => byIdMap.get(id)).filter(Boolean);
    },
    matches(id, ctx) {
      const spec = byIdMap.get(id);
      if (!spec) return false;
      return evaluatePredicate(spec.appliesWhen, ctx);
    },
  });
}
