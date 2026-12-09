import { readFile } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";

import { stripJsoncComments } from "./jsonc.mjs";
import { MEMORY_EVIDENCE_PATH, projectBuiltinMemoryEvidence } from "./builtin-memory-evidence.mjs";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..", "..");

export const BUILTIN_MANIFEST_PATH = "config/manifests/builtin.models.jsonc";
export const REGISTRY_SPECS_PATH = "config/manifests/registry/specs.json";
export const ROUTE_POLICY_PATH = "config/manifests/registry/route-policy.json";
export const MEMORY_ROUTE_POLICY_PATH = "config/manifests/registry/memory-route-policy.json";
export const SGA_CAPABILITY_PATHS = Object.freeze({
  mlx: "config/engine-capabilities/sga/macos-mlx.json",
  candle: "config/engine-capabilities/sga/candle-cuda.json",
});

/** Video models tracked on their own campaign rather than the anchor catalog. */
export const OUT_OF_CATALOG_VIDEO_MODELS = new Set(["minimax_h3", "minimax_h3_ref"]);

/** Prebuilt transformer-only Krea tiers excluded from the standard quant-tier axis. */
const PREBUILT_DIT_TIERS = new Set(["int8-convrot", "w4a8"]);

/**
 * Converter-packed and dense-only lane tier overrides (matching the worker's
 * converter / InstantID dense-tier routing contract without regex-parsing Rust).
 */
export const BACKEND_TIER_OVERRIDES = new Map([
  ["anima_base:mlx", ["bf16", "q4", "q8"]],
  ["anima_aesthetic:mlx", ["bf16", "q4", "q8"]],
  ["anima_turbo:mlx", ["bf16", "q4", "q8"]],
  ["flux2_klein_9b_true_v2:mlx", ["bf16"]],
  ["instantid_realvisxl:candle", ["bf16"]],
  ["iris_3b:mlx", ["bf16"]],
  ["iris_3b:candle", ["bf16"]],
  ["supra2_img:mlx", ["bf16"]],
  ["supra2_img:candle", ["bf16"]],
]);

/**
 * Engine route aliases for video and feature-route models whose `specs.json`
 * entry does not carry an explicit `routes[backend].id` or `memoryStrategyContract.provider`.
 * Every resolved target is still verified against `config/engine-capabilities/sga/*.json`.
 */
const ENGINE_ROUTE_ALIASES = Object.freeze({
  ltx_2_3: { mlx: "ltx_2_3", candle: "ltx_2_3_distilled" },
  ltx_2_3_eros: { mlx: "ltx_2_3" },
  ltx_2_5: { mlx: "ltx_2_5", candle: "ltx_2_5_distilled" },
  pulid_flux_dev: { mlx: "pulid_flux", candle: "pulid_flux" },
  instantid_realvisxl: { mlx: "instantid", candle: "instantid" },
  qwen_image_edit_2511: { mlx: "qwen_image_edit", candle: "qwen_image_edit" },
  qwen_image_edit_2511_lightning: { mlx: "qwen_image_edit", candle: "qwen_image_edit" },
  svd: { mlx: "svd_xt", candle: "svd_xt" },
  wan_2_2: { mlx: "wan2_2_ti2v_5b", candle: "wan2_2_ti2v_5b" },
  wan_2_2_i2v_14b: { mlx: "wan2_2_i2v_14b", candle: "wan2_2_i2v_14b" },
  wan_2_2_t2v_14b: { mlx: "wan2_2_t2v_14b", candle: "wan2_2_t2v_14b" },
  wan_2_2_vace_fun_14b: { mlx: "wan2_2_vace_fun_14b" },
});

/**
 * Video models routed on MLX only even when the engine capability dump lists a
 * generic Candle route (Candle video dispatch does not route `wan_2_2_vace_fun_14b`).
 */
const MLX_ONLY_VIDEO_MODELS = new Set(["wan_2_2_vace_fun_14b"]);

const GENERATION_CAPABILITIES = new Set([
  "text_to_image",
  "image_to_image",
  "edit_image",
  "inpaint_image",
  "character_image",
  "text_to_video",
  "image_to_video",
  "video_to_video",
  "reference_to_video",
  "reference_video_to_video",
  "multi_video_to_video",
  "ads2v",
]);

function sortedUnique(values) {
  return [...new Set(values)].sort((left, right) =>
    left < right ? -1 : left > right ? 1 : 0,
  );
}

export function capabilityHasRoute(capability, routeId) {
  if (!capability || typeof routeId !== "string" || routeId.length === 0) return false;
  return Boolean(
    capability.routes?.[routeId] ||
      capability.feature_routes?.[routeId] ||
      capability.transforms?.[routeId] ||
      capability.transforms?.image?.[routeId],
  );
}

export async function loadTypedSgaCapabilities(root = ROOT) {
  const [mlxBody, candleBody] = await Promise.all([
    readFile(path.join(root, SGA_CAPABILITY_PATHS.mlx), "utf8"),
    readFile(path.join(root, SGA_CAPABILITY_PATHS.candle), "utf8"),
  ]);
  return {
    mlx: JSON.parse(mlxBody),
    candle: JSON.parse(candleBody),
  };
}

function resolveRouteId(model, backend, spec, capability) {
  const fromAlias = ENGINE_ROUTE_ALIASES[model.id]?.[backend];
  if (fromAlias && capabilityHasRoute(capability, fromAlias)) {
    return fromAlias;
  }
  const fromSpec = spec?.routes?.[backend]?.id;
  if (typeof fromSpec === "string" && capabilityHasRoute(capability, fromSpec)) {
    return fromSpec;
  }
  const fromContract = model[backend]?.memoryStrategyContract?.provider;
  if (typeof fromContract === "string" && capabilityHasRoute(capability, fromContract)) {
    return fromContract;
  }
  if (capabilityHasRoute(capability, model.id)) {
    return model.id;
  }
  return null;
}

function deriveBackends(model, spec, routeEntry, capabilities) {
  const backends = [];
  for (const backend of ["mlx", "candle"]) {
    if (backend === "candle" && (model.macOnly || MLX_ONLY_VIDEO_MODELS.has(model.id))) {
      continue;
    }
    const route = resolveRouteId(model, backend, spec, capabilities[backend]);
    if (!route) continue;
    const declaredInManifest = model[backend] !== undefined;
    const routedInPolicy =
      model.type === "video"
        ? backend === "mlx"
          ? Boolean(routeEntry?.videoMlxRouted)
          : Boolean(routeEntry?.candleVideoRouted)
        : backend === "mlx"
          ? Boolean(routeEntry?.mlxRouted)
          : Boolean(routeEntry?.candleRouted);
    if (declaredInManifest || routedInPolicy) {
      backends.push(backend);
    }
  }
  return backends;
}

function deriveTiers(model, backend, route, policyTiersByLane) {
  if (model.id === "ideogram_4_6_dev") {
    const named = backend === "candle" ? ["fp8", "nf4", "int8-convrot"] : [];
    const platforms = backend === "mlx" ? ["macos"] : ["windows", "linux"];
    const primary = (model.downloads ?? []).filter((download) => !download.coRequisite
      && (!download.platforms || platforms.some(platform => download.platforms.includes(platform))));
    return sortedUnique(primary.map(download => download.variant)
      .filter(tier => ["bf16", "q4", "q8", ...named].includes(tier)));
  }
  const override = BACKEND_TIER_OVERRIDES.get(`${model.id}:${backend}`);
  if (override) return [...override];
  const backendTiers = Object.keys(model[backend]?.vramGbByTier ?? {});
  const lanePlatform = backend === "mlx" ? "macos" : "linux";
  const servesLane = (download) =>
    !download.platforms || download.platforms.includes(lanePlatform);
  const routedTiers = policyTiersByLane.get(`${backend}:${route}`) ?? new Set();
  const bundledLane = (model.downloads ?? []).some(
    (download) => typeof download.variant !== "string" && servesLane(download),
  );
  const downloadTiers = (model.downloads ?? [])
    .filter(
      (download) => bundledLane || servesLane(download) || routedTiers.has(download.variant),
    )
    .map((download) => download.variant)
    .filter(
      (variant) =>
        typeof variant === "string" && /^(bf16|fp16|q\d+|nvfp4|fp8r|int\d+)/.test(variant),
    );
  const inferred =
    model[backend]?.quantize === 4
      ? ["q4"]
      : model[backend]?.quantize === 8
        ? ["q8"]
        : [];
  const tiers = sortedUnique([...backendTiers, ...downloadTiers, ...inferred]).filter(
    (tier) => !PREBUILT_DIT_TIERS.has(tier),
  );
  return tiers.length > 0 ? tiers : ["default"];
}

function deriveModes(model) {
  const modes = (model.capabilities ?? []).filter((capability) =>
    GENERATION_CAPABILITIES.has(capability),
  );
  return modes.length > 0 ? sortedUnique(modes) : ["catalog_default"];
}

/**
 * Enumerate the typed memory catalog from `builtin.models.jsonc`, `evidence.json`,
 * `specs.json`, `route-policy.json`, `memory-route-policy.json`, and
 * `config/engine-capabilities/sga/{macos-mlx,candle-cuda}.json`.
 */
export async function loadMemoryCatalog({ root = ROOT } = {}) {
  const [manifestBody, evidenceBody, specsBody, routePolicyBody, memRoutePolicyBody, capabilities] =
    await Promise.all([
      readFile(path.join(root, BUILTIN_MANIFEST_PATH), "utf8"),
      readFile(path.join(root, MEMORY_EVIDENCE_PATH), "utf8"),
      readFile(path.join(root, REGISTRY_SPECS_PATH), "utf8"),
      readFile(path.join(root, ROUTE_POLICY_PATH), "utf8"),
      readFile(path.join(root, MEMORY_ROUTE_POLICY_PATH), "utf8"),
      loadTypedSgaCapabilities(root),
    ]);

  const evidence = JSON.parse(evidenceBody);
  const manifest = projectBuiltinMemoryEvidence(
    JSON.parse(stripJsoncComments(manifestBody)),
    evidence,
  );
  const specs = JSON.parse(specsBody);
  const routePolicy = JSON.parse(routePolicyBody);
  const memRoutePolicy = JSON.parse(memRoutePolicyBody);

  const policyById = new Map();
  for (const row of [...(routePolicy.image ?? []), ...(routePolicy.video ?? [])]) {
    if (!row?.legacyAlias && typeof row?.id === "string") {
      policyById.set(row.id, row);
    }
  }

  const policyTiersByLane = new Map();
  for (const row of memRoutePolicy.declaredRoutes ?? []) {
    const key = `${row.backend}:${row.provider}`;
    const set = policyTiersByLane.get(key) ?? new Set();
    for (const tier of row.tiers ?? []) set.add(tier);
    policyTiersByLane.set(key, set);
  }

  const models = [];
  for (const model of manifest.models ?? []) {
    if (model.type !== "image" && model.type !== "video") continue;
    if (OUT_OF_CATALOG_VIDEO_MODELS.has(model.id)) continue;
    const routeEntry = policyById.get(model.id);
    if (!routeEntry) continue;

    const spec = specs[model.id];
    const backends = deriveBackends(model, spec, routeEntry, capabilities);
    if (backends.length === 0) continue;

    const resolvedRoutes = {};
    const axes = {};
    const modes = deriveModes(model);
    for (const backend of backends) {
      const route = resolveRouteId(model, backend, spec, capabilities[backend]);
      if (!route) {
        throw new Error(
          `memory-catalog: ${model.id} (${backend}) has no matching route in ${SGA_CAPABILITY_PATHS[backend]}`,
        );
      }
      resolvedRoutes[backend] = route;
      axes[backend] = {
        tiers: deriveTiers(model, backend, route, policyTiersByLane),
        modes,
      };
    }

    const resolvedRoute = resolvedRoutes[backends[0]];
    models.push({
      id: model.id,
      name: model.name,
      modality: model.type,
      family: model.family,
      resolvedRoute,
      resolvedRoutes,
      backends,
      axes,
    });
  }

  models.sort((left, right) => (left.id < right.id ? -1 : left.id > right.id ? 1 : 0));

  return {
    models,
    manifest,
    specs,
    evidence,
    capabilities,
  };
}
