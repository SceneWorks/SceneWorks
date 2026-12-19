import { readFile } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";

import { stripJsoncComments } from "./jsonc.mjs";
import { MEMORY_EVIDENCE_PATH, projectBuiltinMemoryEvidence } from "./builtin-memory-evidence.mjs";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..", "..");

/** Identity is the baseline workload of these two dedicated catalog routes. */
export function isNativeIdentityTarget(target) {
  return target?.mode === "character_image" && target.overlay === "identity" && target.referenceCount === 1
    && ((target.modelId === "instantid_realvisxl" && target.provider === "instantid")
      || (target.modelId === "pulid_flux_dev" && target.provider === "pulid_flux"));
}

export function identityRuntimeResidentBytes(record) {
  if (record?.status !== "runtime_complete" || !isNativeIdentityTarget(record.target)
    || record.diagnostics?.execution !== "executed" || record.quality?.result !== "passed"
    || record.loadability?.result !== "passed"
    || !record.scenarios?.some(scenario => scenario.name === "overlay" && scenario.result === "passed")) return null;
  const measurement = (name, unit) => {
    const rows = (record.diagnostics.measurements ?? []).filter(row => row.name === name);
    return rows.length === 1 && rows[0].unit === unit ? rows[0].value : undefined;
  };
  if (measurement("nativeIdentityExecuted", "count") !== 1 || measurement("referenceImages", "count") !== 1) return null;
  const bytes = measurement("identityResidentBytes", "bytes");
  return Number.isSafeInteger(bytes) && bytes > 0 ? bytes : null;
}

export function isCanonicalAnchorOverlay(row) {
  return !row.overlay || row.overlay === "none" || (isNativeIdentityTarget(row)
    && Number.isSafeInteger(row.identityResidentBytes) && row.identityResidentBytes > 0);
}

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

// Preserve the historical unqualified plan key for each lane's original
// calibration pipeline. Other LTX-2.5 weights/decoder pairs have their own key.
export function ltx25CalibrationSuffix(backend, variant, decoder) {
  const baseline = backend === "mlx" ? "dev" : "distilled";
  return variant && decoder && (variant !== baseline || decoder !== "conv") ? `:${variant}:${decoder}` : "";
}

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
  ["supra2_img:mlx", ["bf16"]],
  ["supra2_img:candle", ["bf16"]],
  // Product load_quant defaults VACE-Fun to Q4 and accepts the Q8 override.
  ["wan_2_2_vace_fun_14b:mlx", ["q4", "q8"]],
  ["wan_2_2_vace_fun_14b:candle", ["bf16"]],
]);

const CONVERTER_TIERS = new Map([
  ["anima_quant", ["bf16", "q4", "q8"]],
  ["flux2_klein_diffusers", ["bf16"]],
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
  wan_2_2: { mlx: "wan2_2_ti2v_5b", candle: "wan2_2_ti2v_5b" },
  wan_2_2_i2v_14b: { mlx: "wan2_2_i2v_14b", candle: "wan2_2_i2v_14b" },
  wan_2_2_t2v_14b: { mlx: "wan2_2_t2v_14b", candle: "wan2_2_t2v_14b" },
  wan_2_2_vace_fun_14b: { mlx: "wan2_2_vace_fun_14b", candle: "wan2_2_vace_fun_14b" },
});

const GENERATION_CAPABILITIES = new Set([
  "text_to_image",
  "image_to_image",
  "edit_image",
  "inpaint_image",
  "character_image",
  "text_to_video",
  "image_to_video",
  "reference_to_video",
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
    if (backend === "candle" && model.macOnly) {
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
    const routedByMode = spec?.videoRoutes?.[backend]?.some((mode) =>
      mode.engines?.some((engine) => engine.backend === backend && engine.id === route));
    if (declaredInManifest || routedInPolicy || routedByMode) {
      backends.push(backend);
    }
  }
  return backends;
}

export function deriveTiers(model, backend, route, policyTiersByLane = new Map()) {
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
  if (backend === "mlx" && model.mlx?.requiresConversion) {
    const converted = CONVERTER_TIERS.get(model.mlx.converter);
    if (converted) return [...converted];
  }
  const lanePlatforms = backend === "mlx" ? ["macos"] : ["windows", "linux"];
  const servesLane = (download) =>
    !download.platforms || lanePlatforms.some((platform) => download.platforms.includes(platform));
  const routedTiers = policyTiersByLane.get(`${backend}:${route}`) ?? new Set();
  const primary = (model.downloads ?? []).filter((download) => !download.coRequisite);
  // A shared component (e.g. Gemma for LTX or the Flux text encoder) is not a
  // downloadable transformer tier and cannot make another backend's tiers loadable.
  const bundledLane = primary.some(
    (download) => typeof download.variant !== "string" && servesLane(download),
  );
  const downloadTiers = primary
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
  // Recorded memory values are evidence, never capability declarations. A
  // missing measurement must not remove a model quant from the inventory.
  const tiers = sortedUnique([...downloadTiers, ...inferred]).filter(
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
  const [manifestBody, evidenceBody, specsBody, routePolicyBody, memRoutePolicyBody, strategyBody, anchorClosuresBody, providerClosuresBody, capabilities] =
    await Promise.all([
      readFile(path.join(root, BUILTIN_MANIFEST_PATH), "utf8"),
      readFile(path.join(root, MEMORY_EVIDENCE_PATH), "utf8"),
      readFile(path.join(root, REGISTRY_SPECS_PATH), "utf8"),
      readFile(path.join(root, ROUTE_POLICY_PATH), "utf8"),
      readFile(path.join(root, MEMORY_ROUTE_POLICY_PATH), "utf8"),
      readFile(path.join(root, "config/anchor-lane-default-strategy.json"), "utf8"),
      readFile(path.join(root, "config/anchor-loader-closures.json"), "utf8"),
      readFile(path.join(root, "config/inference-provider-closures.json"), "utf8"),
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
  const calibrationParents = memRoutePolicy.calibrationParents ?? {};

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
      ...(calibrationParents[model.id] ? { calibrationParent: calibrationParents[model.id] } : {}),
    });
  }

  models.sort((left, right) => (left.id < right.id ? -1 : left.id > right.id ? 1 : 0));

  return {
    models,
    manifest,
    specs,
    evidence,
    capabilities,
    calibrationParents,
    defaultStrategy: JSON.parse(strategyBody),
    anchorClosures: JSON.parse(anchorClosuresBody).models,
    providerClosures: JSON.parse(providerClosuresBody).providers,
    distinctCalibrationRoutes: memRoutePolicy.distinctCalibrationRoutes ?? {},
  };
}

/** The calibration population must come from the product catalog, not from an
 * existing plan or retained measurements. Include the separately packaged H3
 * and Iris task routes even though the image/video anchor extractor has a
 * distinct storage contract for them. */
export function calibrationCatalogCells(catalog) {
  const models = [...catalog.models];
  for (const model of catalog.manifest.models) {
    if (!OUT_OF_CATALOG_VIDEO_MODELS.has(model.id) && !["iris_3b_depth", "iris_3b_restore"].includes(model.id)) continue;
    const spec = catalog.specs[model.id];
    const backends = OUT_OF_CATALOG_VIDEO_MODELS.has(model.id)
      ? Object.keys(spec.videoRoutes ?? {})
      : ["mlx", "candle"];
    models.push({
      id: model.id,
      modality: model.type,
      family: model.family,
      backends,
      axes: Object.fromEntries(backends.map((backend) => [backend, {
        tiers: OUT_OF_CATALOG_VIDEO_MODELS.has(model.id) ? deriveTiers(model, backend, "minimax_h3") : ["bf16"],
      }])),
      resolvedRoutes: Object.fromEntries(backends.map((backend) => [backend,
        OUT_OF_CATALOG_VIDEO_MODELS.has(model.id) ? "minimax_h3" : model.id])),
      calibrationParent: catalog.calibrationParents[model.id],
    });
  }
  return models.flatMap((model) => model.backends.flatMap((backend) =>
    model.axes[backend].tiers.map((tier) => ({
      key: `${model.id}:${tier}:${backend}`,
      modelId: model.id,
      modality: model.modality,
      family: model.family,
      backend,
      tier,
      route: model.resolvedRoutes?.[backend] ?? model.resolvedRoute,
      parentKey: model.calibrationParent
        ? `${model.calibrationParent.modelId}:${model.calibrationParent.tierMap?.[tier] ?? tier}:${backend}`
        : null,
    })))).flatMap(cell => {
      if (cell.modelId !== "ltx_2_5") return [cell];
      const manifestModel = catalog.manifest.models.find(model => model.id === cell.modelId);
      const platforms = cell.backend === "mlx" ? ["macos"] : ["windows", "linux"];
      const downloads = manifestModel.downloads.filter(download => !download.coRequisite && download.variant === cell.tier &&
        (!download.platforms || platforms.some(platform => download.platforms.includes(platform))));
      const route = catalog.capabilities[cell.backend].routes[cell.route];
      const decoders = route?.capabilities?.supports_diffusion_decoder ? ["conv", "diffvae"] : ["conv"];
      // Both product lanes accept dev and distilled explicitly. The manifest
      // must ship the selected variant's tier; an absent download is a gap.
      return ["dev", "distilled"].flatMap(transformerVariant => decoders.map(decoder => ({
        ...cell, key: cell.key + ltx25CalibrationSuffix(cell.backend, transformerVariant, decoder), transformerVariant, decoder,
        artifactDeclared: downloads.some(download => download.files?.some(file => file.startsWith(`${transformerVariant}/${cell.tier}/`))),
      })));
    });
}

function plannedEndpointRows(catalog, key, planRows) {
  const backend = key.split(":")[2];
  const residentRows = planRows.filter(([slot, row]) => slot.endsWith(":resident") ||
    (slot === key && ((row.strategy?.rung ?? catalog.defaultStrategy?.lanes?.[backend]?.rung) === "resident" ||
      catalog.defaultStrategy?.enginesThatAlwaysStage?.[backend]?.includes(row.provider))));
  return {
    residentRows,
    optimizedRows: [...planRows.filter(([slot]) => slot.endsWith(":optimized")),
      ...residentRows.filter(([, row]) => row.residentOnly === true)],
  };
}

function plannedEndpoints(catalog, key, planRows) {
  const { residentRows, optimizedRows } = plannedEndpointRows(catalog, key, planRows);
  return { plannedResident: residentRows.length > 0, plannedOptimized: optimizedRows.length > 0 };
}

/** Default campaigns execute one resident and one optimized endpoint per
 * canonical quant. Historical intermediate and optional witnesses remain
 * addressable by explicit key for diagnostics.
 */
export function calibrationEndpointKeys(catalog, plan, backend, { missingOnly = false, store, taskRouteEvidence } = {}) {
  const cells = missingOnly
    ? calibrationInventory(catalog, plan, store, taskRouteEvidence).models.filter(model => model.status === "canonical").flatMap(model => model.cells)
    : calibrationCatalogCells(catalog).filter(cell => !cell.parentKey);
  const keys = [];
  for (const cell of cells.filter(cell => cell.backend === backend)) {
    const resident = plan.anchors[`${cell.key}:resident`] ? `${cell.key}:resident` : cell.key;
    if ((!missingOnly || !cell.resident) && plan.anchors[resident]) keys.push(resident);
    const optimized = `${cell.key}:optimized`;
    if ((!missingOnly || !cell.optimized) && plan.anchors[optimized]) keys.push(optimized);
    if (missingOnly && cell.resident && !cell.optimized && plan.anchors[resident]?.residentOnly) keys.push(resident);
  }
  return keys.sort();
}

/** Reconcile every canonical model quant, including ones with no plan row. */
export function reconcileCalibrationPlan(catalog, plan) {
  const cells = calibrationCatalogCells(catalog);
  const byKey = new Map(cells.map((cell) => [cell.key, cell]));
  const planned = new Map();
  const errors = [];
  const sharedRoutes = new Map();
  for (const cell of cells) {
    if (cell.parentKey || catalog.distinctCalibrationRoutes?.[cell.modelId]) continue;
    const key = `${cell.backend}:${cell.route}`;
    const owners = sharedRoutes.get(key) ?? new Set();
    owners.add(cell.modelId);
    sharedRoutes.set(key, owners);
  }
  for (const [key, owners] of sharedRoutes) {
    if (owners.size > 1) {
      errors.push({ key, status: "ambiguous_calibration_route", reason: `multiple independent models (${[...owners].join(", ")}); declare the canonical parent or distinct execution route` });
    }
  }
  for (const [key, row] of Object.entries(plan.anchors)) {
    const coordinate = key.replace(/:(resident|optimized|lora|resident_large)$/, "");
    const cell = byKey.get(coordinate);
    if (!cell) {
      errors.push({ key, status: "unsupported_plan_cell", reason: "no supported catalog quant" });
      continue;
    }
    if (cell.transformerVariant && (row.transformerVariant !== cell.transformerVariant || row.decoder !== cell.decoder)) {
      errors.push({ key, status: "mismatched_pipeline", reason: "plan row must bind the exact catalog transformer and decoder" });
    }
    if (catalog.anchorClosures && !catalog.anchorClosures[`${cell.modelId}:${cell.backend}`]) {
      errors.push({ key, status: "lane_undeclared", reason: "missing calibration loader closure declaration" });
    }
    if (catalog.providerClosures && !catalog.providerClosures[`${cell.backend}:${row.provider}`]) {
      errors.push({ key, status: "provider_undeclared", reason: `missing provider closure declaration for ${row.provider}` });
    }
    const slots = planned.get(coordinate) ?? [];
    slots.push(key);
    planned.set(coordinate, slots);
  }
  for (const cell of cells) {
    const slots = planned.get(cell.key) ?? [];
    if (cell.artifactDeclared === false) errors.push({ ...cell, status: "missing_variant_artifact", reason: "routed LTX-2.5 transformer variant has no published tier artifact" });
    if (cell.parentKey) {
      const parent = byKey.get(cell.parentKey);
      if (!parent || parent.parentKey || parent.family !== cell.family || parent.modality !== cell.modality) {
        errors.push({ ...cell, status: "invalid_calibration_parent", reason: `incompatible canonical quant ${cell.parentKey}` });
      }
      if (slots.length) errors.push({ ...cell, status: "duplicate_calibration", reason: `derive from ${cell.parentKey}: ${slots.join(", ")}` });
    } else if (!slots.length) {
      errors.push({ ...cell, status: "missing_plan_anchor", reason: "supported canonical quant has no plan slots" });
    } else if (catalog.defaultStrategy) {
      const endpoints = plannedEndpoints(catalog, cell.key, slots.map(slot => [slot, plan.anchors[slot]]));
      if (!endpoints.plannedResident) errors.push({ ...cell, status: "missing_resident_endpoint", reason: "canonical quant has no resident or always-staged baseline" });
      if (!endpoints.plannedOptimized) errors.push({ ...cell, status: "missing_optimized_endpoint", reason: "canonical quant has no fully optimized endpoint or native-proven resident-only declaration" });
    }
  }
  return { cells, errors };
}

// The shared image/video campaign is not the owning execution harness for
// these components. Each entry names its actual consumer so newly introduced
// catalog entries cannot disappear into a generic exclusion.
const COMPONENT_CONSUMERS = Object.freeze({
  flux3_image_klein_pup: "FLUX 3 prompt upsampler; prompt enhancement has its own LLM workload",
  iris_repa_teacher_dinov2_base: "Iris REPA training teacher",
  instantid_face_stack: "InstantID identity preparation (instantid_realvisxl)",
  iris_restore_train_vgg16: "Iris restoration training loss",
  iris_restore_train_lpips_lin: "Iris restoration training loss",
  iris_restore_train_critic_trunk: "Iris restoration training critic",
  clip_vit_l14: "CLIP embedding and identity/quality evaluation component",
  controlnet_tile_sdxl: "SDXL ControlNet Tile overlay",
  pid_qwenimage: "Qwen Image diffusion decoder",
  pid_flux: "FLUX diffusion decoder",
  pid_flux2: "FLUX.2 diffusion decoder",
  pid_sdxl: "SDXL diffusion decoder",
  clap_htsat_unfused: "Audio CLAP scoring encoder",
  taef1: "FLUX preview/training decoder",
  taesdxl: "SDXL preview/training decoder",
  taesd3: "SD3 preview/training decoder",
  taeqi2_1: "Qwen Image preview/training decoder",
  taew2_1: "Wan preview/training decoder",
  taew2_2: "Wan 2.2 preview/training decoder",
  taeltx2_3: "LTX preview/training decoder",
  zimage_turbo_training_adapter_v1: "Z-Image Turbo training adapter",
  zimage_turbo_training_adapter_v2: "Z-Image Turbo training adapter",
  minimax_h3_image_training_adapter_v1: "H3 Image training adapter",
  minimax_h3_image_ostris_training_adapter_v1: "H3 Image training adapter",
  flux2_vae: "FLUX.2 VAE component",
  elatentlpips_sdxl: "SDXL latent perceptual training loss",
  elatentlpips_sd3: "SD3 latent perceptual training loss",
  elatentlpips_flux: "FLUX latent perceptual training loss",
});
const LLM_VLM_MODELS = new Set([
  "prompt_refine_anubis_8b", "qwen_image_2_1_pe_t2i", "qwen_image_2_1_pe_i2i",
  "minimax_h3_image_pe", "joycaption_beta_one", "vision_caption_qwen3vl_8b",
  "vision_sensenova_loop_9b", "vision_describe_qwen3_8_27b", "vision_describe_qwen4_35b_a3b",
  "vision_describe_gemma4_31b", "vision_describe_gemma4_26b_a4b", "starvector_1b", "starvector_8b",
]);
const UTILITY_MODELS = new Set([
  "real_esrgan", "seedvr2_upscaler", "kandinsky_imagesr_2", "sam3_person_segment",
  "sam2_person_segment", "person_detector", "dwpose_pose_detector", "image_ai_detector_pair",
  "mp_facemesh_v2", "depth_anything_v2_small", "depth_anything_v2_base", "depth_anything_v2_large",
  "vitpose_plus_base", "hybrik_resnet34", "sapiens_normal_0_3b",
]);
const AUDIO_UTILITIES = new Set(["mmaudio_small_16k", "mmaudio_large_44k", "whisper_base"]);

// These utilities are dispatched by the worker outside the generator registry.
// Keep their actual execution technology alongside the catalog's platform lane.
const SEPARATE_WORKER_LANES = Object.freeze({
  real_esrgan: { mlx: "ORT/CoreML or CPU", candle: "ORT/CUDA or CPU" },
  seedvr2_upscaler: { mlx: "native SeedVR2", candle: "native SeedVR2" },
  sam3_person_segment: { mlx: "native SAM3", candle: "native SAM3" },
  sam2_person_segment: { mlx: "native SAM2" },
  person_detector: { mlx: "native YOLO11", candle: "ORT/CUDA or CPU" },
  dwpose_pose_detector: { mlx: "ORT/CoreML or CPU", candle: "ORT/CUDA or CPU" },
  image_ai_detector_pair: { mlx: "ORT", candle: "ORT" },
  depth_anything_v2_small: { mlx: "control/training depth estimator", candle: "control/training depth estimator" },
  depth_anything_v2_base: { mlx: "training depth estimator", candle: "training depth estimator" },
  depth_anything_v2_large: { mlx: "training depth estimator", candle: "training depth estimator" },
  mp_facemesh_v2: { mlx: "training/face-analysis landmark estimator", candle: "training/face-analysis landmark estimator" },
  vitpose_plus_base: { mlx: "training pose loss", candle: "training pose loss" },
  hybrik_resnet34: { mlx: "training body loss", candle: "training body loss" },
  sapiens_normal_0_3b: { mlx: "training normal loss", candle: "training normal loss" },
  prompt_refine_anubis_8b: { mlx: "TextLlm prompt refine", candle: "TextLlm prompt refine" },
  qwen_image_2_1_pe_t2i: { mlx: "TextLlm prompt rewrite", candle: "TextLlm prompt rewrite" },
  qwen_image_2_1_pe_i2i: { mlx: "TextLlm vision prompt rewrite", candle: "TextLlm vision prompt rewrite" },
  vision_caption_qwen3vl_8b: { mlx: "TextLlm caption", candle: "TextLlm caption" },
});

function separateCalibrationEvidence(model, catalog, store) {
  const source = catalog.evidence?.[model.id] ?? {};
  const isAudio = model.type === "audio" || AUDIO_UTILITIES.has(model.id);
  const isLlm = LLM_VLM_MODELS.has(model.id);
  const kind = isAudio ? "audio" : isLlm ? "llm_vlm" : UTILITY_MODELS.has(model.id) ? "utility" : null;
  if (!kind) return null;
  const rows = (isAudio ? store.audioAnchors : isLlm ? store.llmVlmAnchors : store.anchors) ?? [];
  const evidence = rows.filter(row => row.modelId === model.id);
  const lanes = Object.keys(source).filter(lane => ["mlx", "candle"].includes(lane));
  const backends = new Set([...lanes, ...evidence.map(row => row.backend)]);
  for (const backend of Object.keys(SEPARATE_WORKER_LANES[model.id] ?? {})) backends.add(backend);
  for (const backend of ["mlx", "candle"]) {
    const caps = catalog.capabilities?.[backend] ?? {};
    const providers = catalog.specs?.[model.id]?.providerRoutes?.[backend] ?? [];
    const repos = (model.downloads ?? []).map(download => download.repo);
    if (providers.length || repos.some(repo => caps.captioners?.[repo]) || caps.transforms?.image?.[model.id] || caps.transcribers?.[model.id]) backends.add(backend);
  }
  for (const backend of ["mlx", "candle"]) if (model[backend]) backends.add(backend);
  // The standalone native audio service uses Candle for both platforms. Utility
  // and LLM routes can have independent runtime registries, so no evidence row
  // is inferred from an unqualified download platform.
  if (!backends.size && isAudio) backends.add("candle");
  const cells = [...backends].flatMap(backend => {
    const facts = source[backend] ?? {};
    const tiers = new Set([...deriveTiers(model, backend, model.id), ...Object.keys(facts.minMemoryGbByTier ?? {}), ...evidence.filter(row => row.backend === backend).map(row => row.tier ?? "default")]);
    return [...tiers].map(tier => {
      const matches = evidence.filter(row => row.backend === backend && (row.tier ?? "default") === tier);
      return { backend, tier, execution: SEPARATE_WORKER_LANES[model.id]?.[backend] ?? kind,
        resident: matches.some(row => ["resident", "resident_and_optimized"].includes(row.anchorRole)), optimized: matches.some(row => ["optimized", "resident_and_optimized"].includes(row.anchorRole)),
        catalogEvidence: facts.measured === true ? "measured_catalog_floor" : facts.minMemoryGb !== undefined || facts.minMemoryGbByTier ? "analytic_catalog_floor" : "missing",
        ...(facts.minMemoryGbByTier?.[tier] !== undefined ? { catalogFloorGb: facts.minMemoryGbByTier[tier] } : facts.minMemoryGb !== undefined ? { catalogFloorGb: facts.minMemoryGb } : {}),
      };
    });
  });
  return { modelId: model.id, type: model.type, status: "separate_evidence", lane: kind,
    reason: model.id === "yue2" ? "config/yue2-memory-profile-plan.json; independent audio profile" :
      `${kind} workload; admission/minimum.rs and registry/evidence.json, plus matching lane anchor rows when present`, cells };
}

/** All registered product entries, including those whose weights are components or
 * whose memory evidence lives outside the shared image/video campaign. */
export function calibrationInventory(catalog, plan, store, taskRouteEvidence = new Map()) {
  const reconciliation = reconcileCalibrationPlan(catalog, plan);
  const byModel = new Map();
  for (const cell of reconciliation.cells) {
    const values = byModel.get(cell.modelId) ?? [];
    values.push(cell);
    byModel.set(cell.modelId, values);
  }
  const records = [...(store.anchors ?? []), ...(store.regimeAnchors ?? [])];
  const endpoints = (key, variant, decoder) => {
    const [id, tier, backend] = key.split(":");
    const matches = row => row.modelId === id && row.tier === tier && row.backend === backend
      && (!variant || row.transformerVariant === variant) && (!decoder || row.decoder === decoder);
    const rows = records.filter(row => matches(row) && isCanonicalAnchorOverlay(row));
    const planRows = Object.entries(plan.anchors).filter(([slot, row]) => (slot === key || slot.startsWith(`${key}:`))
      && (!variant || row.transformerVariant === variant) && (!decoder || row.decoder === decoder));
    const { residentRows, optimizedRows } = plannedEndpointRows(catalog, key, planRows);
    const taskRecordIds = endpointRows => endpointRows.flatMap(([slot]) => taskRouteEvidence.get(slot)?.recordIds ?? []);
    const residentEvidence = [...rows.filter(row => ["resident", "resident_and_optimized"].includes(row.anchorRole)).map(row => row.id), ...taskRecordIds(residentRows)];
    const optimizedEvidence = [...rows.filter(row => ["optimized", "resident_and_optimized"].includes(row.anchorRole)).map(row => row.id), ...taskRecordIds(optimizedRows)];
    return {
      resident: residentEvidence.length > 0,
      optimized: optimizedEvidence.length > 0,
      residentEvidence,
      optimizedEvidence,
      ...plannedEndpoints(catalog, key, planRows),
      measuredLowerBounds: (store.exceededBounds ?? []).filter(matches).map(row => row.id),
      ...(planRows.some(([slot]) => taskRouteEvidence.has(slot)) ? {
        separateTaskCaptures: planRows.map(([slot]) => {
          const capture = taskRouteEvidence.get(slot);
          return { slot, status: !capture ? "missing" : capture.current ? "current" : capture.recordIds.length ? "stale" : "unqualified" };
        }),
      } : {}),
    };
  };
  const models = catalog.manifest.models.map((model) => {
    const cells = byModel.get(model.id) ?? [];
    if (cells.length) return {
      modelId: model.id,
      type: model.type,
      status: cells[0].parentKey ? "derived" : "canonical",
      cells: cells.map((cell) => ({ ...cell, ...endpoints(cell.parentKey ?? cell.key, cell.transformerVariant, cell.decoder) })),
      // Named execution components (including MOSS DMD/FP32 and decoder
      // alternatives) remain visible as separate workload obligations.
      conditionalComponents: (model.conditionalComponents ?? []).map(component => ({
        componentId: component.componentId, repository: component.repo,
        requiredFor: component.requiredFor ?? [],
      })),
      ...(model.id === "krea_2_turbo" ? { namedTiers: ["int8-convrot", "w4a8"].map(tier => ({
        backend: "candle", tier, status: "separate_evidence", source: "registry/evidence.json; prebuilt transformer routes",
        residentGb: catalog.evidence[model.id]?.candle?.vramGbByTier?.[tier],
        stagedGb: catalog.evidence[model.id]?.candle?.sequentialPeakGb?.[tier],
      })) } : {}),
      ...(model.id === "ltx_2_5" ? {
        pipelineCells: cells.map(cell => ({ key: cell.key, transformerVariant: cell.transformerVariant, decoder: cell.decoder,
          ...endpoints(cell.key, cell.transformerVariant, cell.decoder),
          componentDeltaEvidence: (store.componentDeltas ?? []).filter(row => row.modelId === model.id && row.backend === cell.backend && row.tier === cell.tier && [cell.transformerVariant, cell.decoder].includes(row.to)).map(row => row.id),
        })),
      } : {}),
    };
    if (COMPONENT_CONSUMERS[model.id]) return { modelId: model.id, type: model.type,
      status: "component_only", reason: COMPONENT_CONSUMERS[model.id], cells: [] };
    const separate = separateCalibrationEvidence(model, catalog, store);
    if (separate) return separate;
    reconciliation.errors.push({ key: model.id, status: "unclassified_catalog_entry", reason: "No canonical target, component consumer or separate calibration lane is declared" });
    return { modelId: model.id, type: model.type, status: "unclassified", cells: [] };
  });
  // The training provider exports are their own registry, with mode-dependent
  // measurements owned by trainingAnchors. Never count image inference as a
  // training measurement, including the independently trainable MOSS SFT.
  const training = Object.entries(catalog.capabilities ?? {}).flatMap(([backend, capability]) =>
    Object.entries(capability.trainers ?? {}).map(([provider, trainer]) => ({
      provider, backend,
      modes: [trainer.supports_lora || trainer.supports_lokr ? "adapter" : null, trainer.supports_full_finetune ? "full" : null, trainer.supports_control ? "controlnet" : null].filter(Boolean),
      evidence: (store.trainingAnchors ?? []).filter(row => row.modelId === provider && row.backend === backend).map(row => ({ id: row.id, tier: row.tier, mode: row.mode, anchorRole: row.anchorRole })),
      source: "native SGA trainers; training memory admission",
    })));
  return { ...reconciliation, models, training };
}
