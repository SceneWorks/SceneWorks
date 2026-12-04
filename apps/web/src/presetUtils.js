import { issue } from "./validation/issues.js";
import { pickClosestResolution } from "./resolutionMatch.js";

export const noPresetId = "__no_preset__";

// LoRA-per-job / per-preset caps (sc-8936, F-134). Single source of truth for the web:
// previously the same numbers were hand-copied as bare literals across the Image/Video
// studios, the Character Studio picker, and the Preset Manager, so raising a cap (already
// done once, 3 -> 4/5) meant hunting scattered magic numbers and left stale "/3" badges.
//
// These MUST stay in sync with the worker guards (single source of truth on that side):
//   - MAX_JOB_LORAS_TOTAL == crates/sceneworks-core/src/lora_family.rs::MAX_JOB_LORAS (10):
//     the hard per-job total the generation path rejects above (builtin + user combined).
//   - MAX_USER_JOB_LORAS (9): the user-selectable cap the studio pickers enforce, leaving
//     headroom for one auto-applied builtin LoRA within the total (pick 9 -> total 10).
//   - MAX_PRESET_LORAS == the recipe-preset normalizer's cap (10): LoRAs a saved preset holds.
export const MAX_JOB_LORAS_TOTAL = 10;
export const MAX_USER_JOB_LORAS = MAX_JOB_LORAS_TOTAL - 1;
export const MAX_PRESET_LORAS = MAX_JOB_LORAS_TOTAL;

// LoRA apply-weight slider bounds. Single source of truth so the range can't drift
// between surfaces — it used to: the studios' pickers were 0..2 while the Preset
// Manager (and character-LoRA editor) were -2..2, and a preset LoRA that landed on
// the -2..2 slider's *center* (0) generated at scale 0 with no effect, reading as
// "the preset's LoRA isn't applied". The scale is bidirectional on purpose: many
// LoRAs (Civitai "slider" LoRAs — Detail Tweaker, age/weight/style axes) are trained
// to be run negative for the inverse direction, and 0 is a valid neutral. Applies to
// user-selected LoRA weights only; specialized magnitude knobs (edit/identity
// strength, ControlNet pose-lock) keep their own semantics-specific ranges. The
// recipe-preset normalizer (apps/rust-api/src/recipe_presets.rs) accepts the same
// -2..=2 band. The worker applies the weight as a raw adapter scale (no clamp).
export const LORA_WEIGHT_MIN = -2;
export const LORA_WEIGHT_MAX = 2;
export const LORA_WEIGHT_STEP = 0.05;

export function rememberPresetDefault(snapshots, key, currentValue, appliedValue) {
  const previousSnapshot = snapshots.current[key];
  snapshots.current[key] = {
    appliedValue,
    previousValue:
      previousSnapshot && Object.is(currentValue, previousSnapshot.appliedValue)
        ? previousSnapshot.previousValue
        : currentValue,
  };
}

export function clearPresetDefault(setter, snapshots, key) {
  const snapshot = snapshots.current[key];
  if (!snapshot) {
    return;
  }
  setter((current) => (Object.is(current, snapshot.appliedValue) ? snapshot.previousValue : current));
  delete snapshots.current[key];
}

export const defaultModesByWorkflow = {
  text_to_image: ["text_to_image", "character_image"],
  edit_image: ["edit_image"],
  image_to_video: ["image_to_video"],
  text_to_video: ["text_to_video"],
  first_last_frame: ["first_last_frame"],
  reference_to_video: ["reference_to_video"],
};

export const modeLabels = {
  text_to_image: "Text",
  edit_image: "Edit",
  character_image: "Character",
  image_to_video: "Image Video",
  text_to_video: "Text Video",
  first_last_frame: "First/Last",
  reference_to_video: "Reference Video",
};

export function workflowModelType(workflow) {
  return workflow?.includes("video") || workflow === "first_last_frame" ? "video" : "image";
}

export function workflowModes(workflow) {
  return defaultModesByWorkflow[workflow] ?? [workflow].filter(Boolean);
}

export function compactModeList(workflow) {
  return workflowModes(workflow).map((mode) => modeLabels[mode] ?? mode).join(", ");
}

// Pull the raw families array out of a LoRA/model entry or a lora_import job
// snapshot, trying the various shapes producers use. Pass includeManifest for
// import-job snapshots, whose family metadata lives under payload.manifestEntry.
// Output is raw (unnormalized) — callers that match should normalizeFamilies().
export function extractFamilies(item, { includeManifest = false } = {}) {
  const compatibility = item?.compatibility ?? {};
  const manifest = item?.payload?.manifestEntry ?? {};
  const manifestCompatibility = manifest?.compatibility ?? {};
  const values =
    item?.families ??
    item?.compatibleFamilies ??
    item?.modelFamilies ??
    compatibility.families ??
    (includeManifest
      ? manifest.families ??
        manifest.compatibleFamilies ??
        manifest.modelFamilies ??
        manifestCompatibility.families ??
        item?.payload?.family ??
        manifest.family ??
        item?.family ??
        []
      : item?.family
        ? [item.family]
        : []);
  return Array.isArray(values) ? values : [values].filter(Boolean);
}

export function loraFamilies(lora) {
  return normalizeFamilies(extractFamilies(lora));
}

export function modelLoraFamilies(model) {
  const compatibility = model?.loraCompatibility ?? {};
  const values =
    model?.families ??
    model?.compatibleFamilies ??
    model?.modelFamilies ??
    model?.loraFamilies ??
    compatibility.families ??
    (model?.family ? [model.family] : []);
  return normalizeFamilies(values);
}

// Architecture families a model can load LoRAs from *in addition to* the families it
// declares — the web mirror of the backend registry `extra_compatible_lora_families`
// (crates/sceneworks-core/src/lora_family.rs), which is what `accepted_lora_families`
// (and therefore the worker's generate-time gate) already honors. Without this mirror the
// picker is STRICTER than the backend: it would hide a LoRA the backend would happily run,
// which is the failure this table exists to close (sc-15017).
//
// ⚠️ Keyed by the MODEL's family and read in ONE direction only, exactly like the backend:
// `krea-realtime` accepts `wan-video` LoRAs (Krea Realtime 14B's DiT is Wan 2.1 T2V 14B
// weight-for-weight), but a `wan-video` model is NOT thereby given `krea-realtime` LoRAs —
// there is no entry under `wan-video`, so the relation cannot run backwards. Same shape for
// Chroma (FLUX.1-derived) and the FLUX.2 klein/dev variants, whose LoRAs are detected and
// declared as the base `flux2`.
//
// Exported so `presetUtils.test.jsx` can parse the Rust registry's own match arms off disk and
// assert the two tables are EQUAL — "keep in lockstep" as a gate, not a comment. Each entry's two
// directions are pinned separately too, so a table copied blindly in both directions is also red.
export const EXTRA_COMPATIBLE_LORA_FAMILIES = {
  chroma: ["flux"],
  "flux2-klein": ["flux2"],
  "flux2-dev": ["flux2"],
  "krea-realtime": ["wan-video"],
  // sc-18200: SCAIL-2's DiT is Wan2.1-I2V-14B-derived and ships the raw I2V module names, so Wan
  // LoRAs resolve against it — the bundled `scail2_lightning` speed toggle IS a lightx2v Wan2.1-I2V
  // adapter. Mirrored here for the same reason as the entries above: without it the picker would be
  // stricter than the backend and hide a Wan LoRA the job-creation gate now accepts on SCAIL-2.
  scail2: ["wan-video"],
};

// Every LoRA family `model` can load: the families it declares plus their
// extra-compatible families (the web twin of the backend `accepted_lora_families`).
// Normalized and de-duplicated. Empty when the model declares nothing — callers treat
// that as "cannot gate" and stay permissive.
export function acceptedLoraFamilies(model) {
  const declared = modelLoraFamilies(model);
  const accepted = [...declared];
  for (const family of declared) {
    for (const extra of EXTRA_COMPATIBLE_LORA_FAMILIES[family] ?? []) {
      if (!accepted.includes(extra)) {
        accepted.push(extra);
      }
    }
  }
  return accepted;
}

export function normalizeLoraFamily(family) {
  const normalized = String(family ?? "").trim().toLowerCase().replaceAll("_", "-");
  // Mirror the backend's canonical resolver: the separator-less `krea2` (ostris
  // ai-toolkit's `ss_base_model_version`) means the same family as `krea-2`/`krea_2`,
  // which the `_`->`-` step alone can't unify. Explicit alias, not a blind strip.
  return normalized === "krea2" ? "krea-2" : normalized;
}

// The family sentence appended to a "LoRA import queued" message. With Auto-detect, an uploaded
// file is inspected when the job is queued: a resolved family is reported; an unresolved one gets
// a notice telling the user to choose it, because a family-less LoRA is offered to no model
// (sc-24163, epic 24107 E10 — undeterminable families are surfaced, never guessed). A URL import is
// only inspected after download, so nothing is claimed for it here.
export function loraImportFamilyNote({ chosenFamily, resolvedFamily, isFileImport }) {
  if (chosenFamily) return "";
  if (resolvedFamily) return ` Detected family: ${normalizeLoraFamily(resolvedFamily)}.`;
  if (!isFileImport) return "";
  return " Choose family under LoRAs.";
}

export function normalizeFamilies(values) {
  return (Array.isArray(values) ? values : [values])
    .map(normalizeLoraFamily)
    .filter(Boolean);
}

// True when a LoRA declares at least one resolvable architecture family. A
// family-less LoRA — e.g. an external ComfyUI adapter whose on-disk format the
// detector doesn't recognize (sc-10452 scan, sc-10509) — can never pass the API's
// generate-time compatibility gate (`validate_lora_specs_for_model` 400s on an
// empty family). It must not be selectable in any picker, not even under the
// "Show incompatible" escape hatch, which overrides a known-but-mismatched family,
// not an unknown one. Model Manager still lists it, flagged unusable, so the user
// sees the file was found.
export function loraHasResolvableFamily(lora) {
  return loraFamilies(lora).length > 0;
}

function isSensenovaU1Model(model) {
  return (
    normalizeLoraFamily(model?.family) === "sensenova-u1" ||
    String(model?.id ?? "").trim().toLowerCase().startsWith("sensenova_u1_")
  );
}

export function loraMatchesModel(lora, model) {
  // SenseNova has no diffusion-LoRA merge path. Its six builtin manifests intentionally omit
  // `loraCompatibility` (an absent advertisement is the only schema-valid representation), while
  // the two pre-catalog fallback rows are identified by id. Fail closed before the generic
  // no-family permissive branch so startup/catalog loading cannot surface an adapter the worker
  // deliberately cannot consume.
  if (isSensenovaU1Model(model)) {
    return false;
  }
  // The API WITHDREW this model's synthesized LoRA advertisement because no backend lane on this
  // deployment can honour it — an imported checkpoint whose active loaders
  // deliberately reject inference adapters, or a ComfyUI Qwen-Image tree whose registered
  // provider accepts the imported transformer assembly but advertises no adapter format.
  // Fail CLOSED, and check this BEFORE the family test: the withdrawal also empties
  // `loraCompatibility.families`, which would otherwise fall into the "cannot gate" permissive
  // branch below and keep offering every LoRA — a selection the API now 400s on. The models the
  // backend CAN serve adapters for are untouched and keep their families.
  if (model?.loraCompatibility?.supported === false) {
    return false;
  }
  // The model's DECLARED families plus its extra-compatible ones, so the picker matches the
  // backend's `accepted_lora_families` rather than being stricter than it (sc-15017 — Krea
  // Realtime 14B declares `krea-realtime` and additionally loads `wan-video` LoRAs). The
  // relation is one-directional: nothing here gives a Wan model Krea-Realtime LoRAs.
  const modelFamilies = acceptedLoraFamilies(model);
  const families = loraFamilies(lora);
  // Model side stays permissive: when no model is selected yet, or a model
  // declares no LoRA families, we can't gate — keep showing the LoRA (preset
  // application, the "still importing" warning, and the no-model picker all rely
  // on this). LoRA side fails CLOSED (sc-10509): a LoRA that declares no
  // resolvable family can never pass the API's `validate_lora_specs_for_model`
  // (it 400s on an empty family), so — once there IS a model family to gate
  // against — it is not offered, rather than the old fail-open that surfaced a
  // dead-end selection. External ComfyUI scan rows are the first source to emit
  // family-less LoRAs at scale.
  if (!modelFamilies.length) {
    return true;
  }
  if (!families.some((family) => modelFamilies.includes(family))) {
    return false;
  }
  // The DECLARED-PARTITION gate (sc-19563), mirroring `validate_lora_specs_for_model`'s. A LoRA
  // may name the exact model ids it is for, which is the case `family` cannot express: MiniMax-H3's
  // `minimax_h3` and `minimax_h3_ref` are one architecture and one family, so the family test above
  // passes both ways, and lightx2v's fl2v and ref2v turbo adapters are distilled for one partition
  // each. Without this the picker keeps offering the mismatched adapter and the API 400s on it —
  // the dead-end selection the sc-10509 comment above describes.
  //
  // Absent `modelIds` means family gating alone, so no existing LoRA is affected. Gated on the
  // model actually having an id: with no model selected there is nothing to compare against, and
  // the permissive branch above already covers that case.
  // The Iris TASK gate (sc-25681), mirroring the API's `iris_adapter_refusal`: Iris's generation,
  // depth and restoration backbones share one architecture, so family cannot tell their adapters
  // apart. A model declaring `loraCompatibility.irisTask` is offered only adapters whose recorded
  // `irisTask` stamp matches (an unstamped adapter is never offered — the API would refuse it), and
  // whose recorded base model, if any, is this model.
  // A trained full Iris checkpoint is listed under its own id but RUNS on its engine (the API aliases
  // it onto `iris_3b` before the adapter gate), so an adapter's recorded base is compared with that
  // engine id — a `baseModel: iris_3b` adapter is offered for the trained checkpoint too.
  // Exact training checkpoint identity is separate from family and adapter download identity.
  // Explicitly declaring this contract fails closed for unstamped or mismatched adapters.
  const compatibility = model?.loraCompatibility;
  if (compatibility && Object.hasOwn(compatibility, "baseModel")) {
    if (typeof compatibility.baseModel !== "string" || !compatibility.baseModel || lora?.baseModel !== compatibility.baseModel) return false;
  }
  if (compatibility && Object.hasOwn(compatibility, "baseRevision")) {
    if (typeof compatibility.baseRevision !== "string" || !compatibility.baseRevision || lora?.baseRevision !== compatibility.baseRevision) return false;
  }
  if (compatibility && Object.hasOwn(compatibility, "adapterKinds")) {
    const kinds = compatibility.adapterKinds;
    const kind = typeof lora?.networkType === "string" ? lora.networkType.toLowerCase() : "";
    if (!Array.isArray(kinds) || !kinds.length || !kind || !kinds.includes(kind)) return false;
  }
  const irisTask = model?.loraCompatibility?.irisTask;
  if (irisTask) {
    if (lora?.irisTask !== irisTask) return false;
    const base = lora?.baseModel ?? lora?.base_model;
    const engineId = model?.trainedCheckpoint?.engineModel ?? model?.id;
    if (base && engineId && base !== engineId) return false;
  }
  // An imported MiniMax-H3 finetune keeps its own id but renders as the partition it declares, so
  // the API serves `adapterPartitionModels` — the partition ids it also answers for — and the gate
  // accepts a LoRA declared for any of them (the turbo adapters on a finetune).
  const declaredModelIds = loraModelIds(lora);
  if (declaredModelIds.length && model?.id) {
    const answersFor = [model.id, ...(Array.isArray(model.adapterPartitionModels) ? model.adapterPartitionModels : [])];
    if (!declaredModelIds.some((id) => answersFor.includes(id))) {
      return false;
    }
  }
  // MOSS Base and SFT share the `moss-image` family AND accept each other's adapters
  // (epic 27933, 2026-10-29): the two checkpoints are one transformer architecture, so a
  // recorded base is provenance, never a picker gate. Any moss-image adapter — either parent,
  // or a family-assigned row with no base at all — is offered on both models, mirroring the API
  // gate, which no longer base-gates `moss-image`. The family test above is the whole rule.
  const trainedBase = lora?.baseModel ?? lora?.base_model;
  // LTX-2.3 and LTX-2.5 deliberately keep one architecture family for routing, but their adapter
  // contracts are not interchangeable. Training/import outputs record `baseModel`; mirror the API
  // gate so a 2.3 output is never offered in the 2.5 picker (or vice versa), and fail closed for an
  // unstamped family-only adapter on 2.5. Eros is the same 2.3 backbone.
  if (
    families.includes("ltx-video") &&
    model?.id === "ltx_2_5" &&
    !trainedBase &&
    !declaredModelIds.length
  ) {
    return false;
  }
  if (families.includes("ltx-video") && trainedBase && model?.id) {
    const ltx23 = new Set(["ltx_2_3", "ltx_2_3_eros"]);
    return (
      (ltx23.has(trainedBase) && ltx23.has(model.id)) ||
      (trainedBase === "ltx_2_5" && model.id === "ltx_2_5")
    );
  }
  return true;
}

// `model` as the LoRA gate should see it for a request in `mode`. A HYBRID MiniMax-H3 import serves
// both partitions (`adapterPartitionModels` lists both), but one request runs exactly one of them —
// a `reference_to_video` render the reference partition, every other mode the base one — and the
// API narrows it the same way (`entry_adapter_partition_models`). Without this the picker keeps an
// fl2v turbo adapter on a reference render that the API refuses at enqueue. Every other model
// (and an absent mode) is returned unchanged, same identity, so memoized consumers stay stable.
export function loraModelForMode(model, mode) {
  const partitions = model?.adapterPartitionModels;
  if (!Array.isArray(partitions) || partitions.length < 2 || typeof mode !== "string" || !mode.trim()) {
    return model;
  }
  const isRef = mode.trim() === "reference_to_video";
  const partition = isRef ? "minimax_h3_ref" : "minimax_h3";
  return partitions.includes(partition)
    ? {
        ...model,
        adapterPartitionModels: [partition],
        minimaxH3Partition: isRef ? "ref2va" : "fl2va",
      }
    : model;
}

// The exact model ids a LoRA declares it is for (sc-19563), or `[]` when it declares none.
// Mirrors the API's `lora_model_ids`, including the snake_case alias an inline spec may carry.
export function loraModelIds(lora) {
  for (const key of ['modelIds', 'model_ids']) {
    const raw = lora?.[key];
    if (Array.isArray(raw)) {
      const ids = raw
        .filter((id) => typeof id === 'string')
        .map((id) => id.trim())
        .filter(Boolean);
      if (ids.length) {
        return ids;
      }
    }
  }
  return [];
}

// Resolve an edit-capable model whose family matches the asset's generating model.
// Prefers the exact generating model when it can edit, then any same-family
// edit-capable model; returns null so Image Studio keeps its default edit model
// when nothing matches.
export function editModelForAsset(asset, imageModels) {
  const sourceModelId = asset?.recipe?.model;
  if (!sourceModelId) {
    return null;
  }
  const models = Array.isArray(imageModels) ? imageModels : [];
  const canEdit = (item) => {
    const caps = item?.capabilities ?? [];
    return caps.includes("edit_image") || caps.includes("image_edit");
  };
  const sourceModel = models.find((item) => item.id === sourceModelId);
  if (sourceModel && canEdit(sourceModel)) {
    return sourceModel.id;
  }
  const families = modelLoraFamilies(sourceModel ?? { family: sourceModelId });
  if (families.length) {
    const sibling = models.find(
      (item) => canEdit(item) && modelLoraFamilies(item).some((family) => families.includes(family)),
    );
    if (sibling) {
      return sibling.id;
    }
  }
  return null;
}

export function loraLooksLikeIcLora(lora) {
  if (lora?.icLora === true || lora?.isIcLora === true) {
    return true;
  }
  if (String(lora?.conditioningRole ?? "").trim().toLowerCase().replaceAll("-", "_") === "ic_lora") {
    return true;
  }
  const source = lora?.source ?? {};
  const files = Array.isArray(source.files) ? source.files : Array.isArray(lora?.files) ? lora.files : [];
  const text = [
    lora?.id,
    lora?.loraId,
    lora?.name,
    lora?.displayName,
    lora?.installedPath,
    lora?.sourcePath,
    lora?.path,
    source.repo,
    source.file,
    source.path,
    ...files,
  ]
    .filter(Boolean)
    .join(" ")
    .toLowerCase()
    .replaceAll("_", "-");
  return text.includes("ic-lora") || text.includes("ltx-2-3-ic-");
}

// A Krea-style image-edit LoRA (epic 10871): declares `conditioningRole: image_edit` (the image
// sibling of `ic_lora`). Unlike IC-LoRAs there is no filename/id convention to fall back on — the
// role is the only signal — so this is a strict role/flag test, matching the worker's
// `lora_declares_image_edit_role`. Selecting one activates the dual-conditioning edit recipe; the
// base can't edit without it.
export function loraLooksLikeImageEditLora(lora) {
  if (lora?.imageEditLora === true) {
    return true;
  }
  return (
    String(lora?.conditioningRole ?? "").trim().toLowerCase().replaceAll("-", "_") === "image_edit"
  );
}

// The image-edit LoRA a model's edit mode requires, resolved from the LoRA catalog (installed or
// not), or null. A model "needs an edit LoRA" exactly when a compatible `image_edit`-role LoRA
// exists — today only Krea 2 (the `krea2_identity_edit` builtin, family `krea_2`); other edit
// models (Qwen-Image-Edit, FLUX.2) have none, so this returns null and their edit is unaffected.
export function findModelEditLora(loras, model) {
  if (!Array.isArray(loras) || !model) {
    return null;
  }
  return loras.find((lora) => loraLooksLikeImageEditLora(lora) && loraMatchesModel(lora, model)) ?? null;
}

// Whether a catalog LoRA's weights are present locally (downloaded). Built-in LoRAs referenced
// from Hugging Face start `installState: "missing"` until fetched; the worker can't load a missing
// file (it does not download at job time), so an auto-applied edit LoRA must clear this first.
export function loraIsInstalled(lora) {
  return Boolean(lora) && lora.installState !== "missing";
}

export function presetMatchesWorkflow(preset, mode) {
  // General (model-agnostic) presets stack onto any model in any workflow, so they match
  // every mode (epic 11949). Model presets keep their workflow/modes gating.
  if (preset?.kind === "general") {
    return true;
  }
  // A preset has one primary workflow for persistence, but modes describe every
  // Studio entry point where the picker should surface it.
  if (preset?.modes?.length) {
    return preset.modes.includes(mode);
  }
  return preset?.workflow === mode;
}

export function presetMatchesModel(preset, model, models = null) {
  if (!preset?.model || !model?.id) {
    return true;
  }
  if (preset.model === model.id) {
    return true;
  }
  // Family-aware fallback: a preset pinned to a sibling model still applies when
  // both models share a LoRA family (e.g. an ltx_2_3 preset under ltx_2_3_eros —
  // both "ltx-video"). Needs the catalog to resolve the preset's pinned model id
  // into its family; without it (e.g. offline fallback) we stay strict.
  if (Array.isArray(models)) {
    const presetModelFamilies = modelLoraFamilies(models.find((item) => item.id === preset.model));
    const modelFamilies = modelLoraFamilies(model);
    return (
      presetModelFamilies.length > 0 &&
      modelFamilies.length > 0 &&
      presetModelFamilies.some((family) => modelFamilies.includes(family))
    );
  }
  return false;
}

export function presetLoras(preset) {
  return preset?.loras ?? preset?.builtInLoras ?? [];
}

export function presetLoraId(presetLora) {
  return typeof presetLora === "string" ? presetLora : presetLora?.id ?? presetLora?.loraId;
}

// The apply weight a LoRA starts at when nothing explicit is recorded for it — ONE neutral 1.0 for
// every family. There is deliberately no per-family table: the sole exception used to be krea-2 at
// 1.5 (sc-7579 / sc-7932 — Krea 2's distilled, CFG-free Turbo attenuates Raw-trained LoRAs), which
// overshot in practice and landed fresh picks over-applied. A model that genuinely wants a
// different starting point should ship `defaultWeight` on the LoRA's own manifest entry rather than
// reintroduce a family branch here.
//
// ⚠️ Mirrored by the API's `DEFAULT_LORA_WEIGHT` (apps/rust-api/src/recipe_presets.rs); the two MUST
// agree or a preset applies at a weight the studio never showed. This is still a DEFAULT — an
// explicit preset weight, a stored `defaultWeight`, or the LoRA's own `weight` still wins.
const DEFAULT_LORA_WEIGHT = 1.0;

export function loraWeight(lora, presetLora = {}) {
  const value = Number(presetLora.weight ?? lora?.defaultWeight ?? lora?.weight ?? DEFAULT_LORA_WEIGHT);
  return Number.isFinite(value) ? value : DEFAULT_LORA_WEIGHT;
}

// Resolve a preset's declared LoRAs into [{ id, weight }] entries ready to seed into the
// studio's visible LoRA picker. Only LoRAs present in `catalogLoras` (the studio's
// installed + model-compatible set) are returned — a preset LoRA that isn't installed or
// isn't compatible can't be a live selection, so it's left out (the preset guidance strip
// still surfaces it). Weight resolution matches the server's preset_lora_weight (explicit
// preset weight → catalog defaultWeight/weight → family fallback), so the seeded weight is
// exactly what a plain preset job would have applied.
export function presetLoraSeedEntries(preset, catalogLoras = []) {
  const byId = new Map(catalogLoras.map((lora) => [lora.id, lora]));
  const entries = [];
  const seen = new Set();
  for (const presetLora of presetLoras(preset)) {
    const id = presetLoraId(presetLora);
    if (!id || seen.has(id)) {
      continue;
    }
    const catalogLora = byId.get(id);
    if (!catalogLora) {
      continue;
    }
    seen.add(id);
    entries.push({ id, weight: loraWeight(catalogLora, presetLora) });
  }
  return entries;
}

export function serializePresetLora(lora, presetLora = {}) {
  const id = presetLoraId(presetLora) ?? lora?.id;
  return {
    id,
    name: lora?.name ?? presetLora?.name ?? presetLora?.displayName ?? id,
    scope: lora?.scope ?? presetLora?.scope ?? "global",
    weight: loraWeight(lora, presetLora),
    triggerWords: lora?.triggerWords ?? [],
    compatibility: lora?.compatibility ?? presetLora?.compatibility ?? {},
    icLora: lora?.icLora ?? presetLora?.icLora ?? false,
    conditioningRole: lora?.conditioningRole ?? presetLora?.conditioningRole ?? null,
    // Sampling-regime role (`accelerator`, sc-13882) — round-tripped alongside `conditioningRole` so a
    // preset-managed accelerator LoRA still switches Krea 2 Raw to the turbo regime (epic 13879 S3).
    role: lora?.role ?? presetLora?.role ?? null,
    installedPath: lora?.installedPath ?? presetLora?.installedPath ?? null,
    source: lora?.source ?? presetLora?.source ?? null,
    presetManaged: true,
  };
}

export function serializeLora(lora, override = {}) {
  return {
    id: lora.id,
    name: lora.name ?? lora.id,
    scope: lora.scope ?? "global",
    weight: Number.isFinite(Number(override.weight)) ? Number(override.weight) : loraWeight(lora),
    triggerWords: lora.triggerWords ?? [],
    notes: lora.notes ?? "",
    compatibility: lora.compatibility ?? {},
    family: lora.family ?? null,
    families: lora.families ?? null,
    compatibleFamilies: lora.compatibleFamilies ?? null,
    modelFamilies: lora.modelFamilies ?? null,
    installedPath: lora.installedPath ?? null,
    sourcePath: lora.sourcePath ?? null,
    source: lora.source ?? null,
    // The conditioning role (`ic_lora` / `image_edit`) is what tells the worker a LoRA
    // is more than a plain style adapter — an LTX IC-LoRA or a Krea image-edit LoRA
    // (epic 10871). The worker reads it straight off the payload `loras` entry (no catalog
    // re-lookup), so it MUST round-trip here: without it, a selected edit LoRA fails the
    // edit lane's role check (R5) even though the user picked it. `icLora` rides along for
    // the flag-based half of the same test.
    conditioningRole: lora.conditioningRole ?? null,
    // The sampling-regime role (`accelerator`, sc-13882) is the sibling of `conditioningRole`: it
    // tells the worker a selected LoRA is a step-distill / turbo adapter, switching a Krea 2 Raw t2i
    // job to the turbo sampling regime (fixed mu 1.15 / ~8 steps / CFG-off — epic 13879 S3, sc-13883).
    // The worker reads it straight off the payload `loras` entry, so it MUST round-trip here — without
    // it a picked accelerator loads only as a plain additive residual and Raw still runs its 52-step
    // true-CFG regime.
    role: lora.role ?? null,
    icLora: lora.icLora ?? false,
    // `installedPath` points at the LoRA directory; for trained LoRAs that
    // directory also holds step checkpoints, so the worker must be told the
    // exact adapter file. Forward the manifest's declared `files`/`file` —
    // without them the worker falls back to the first .safetensors on disk and
    // can load an early checkpoint instead of the final adapter.
    files: lora.files ?? null,
    file: lora.file ?? null,
    presetManaged: Boolean(lora.presetManaged),
  };
}

export function presetLoraDetails(preset, loras) {
  return presetLoras(preset)
    .map((presetLora) => {
      const id = presetLoraId(presetLora);
      const lora = loras.find((item) => item.id === id);
      return lora
        ? { ...serializePresetLora(lora, presetLora), missing: lora.installState === "missing" }
        : { id, name: id, weight: loraWeight(null, presetLora), missing: true };
    })
    .filter((lora) => lora.id);
}

export function presetPromptParts(preset) {
  return [preset?.prompt?.prefix, preset?.prompt?.suffix]
    .map((part) => String(part ?? "").trim())
    .filter(Boolean);
}

function trimmedFragment(preset, key) {
  const value = preset?.prompt?.[key];
  return typeof value === "string" ? value.trim() : "";
}

const ASPECT_RATIO_RE = /^[0-9]+:[0-9]+$/;

// Compose the effective generation inputs from the optional base model preset, the ordered
// general-preset stack, and the user's own prompt/negative (epic 11949). Fragments compose
// FLAT, not as nested wraps: base prefix/suffix bracket the whole thing (outermost), the
// stacked general fragments fill in between in selection order. This is what keeps stacking
// several presets from turning into an unreadable mess — and the studio surfaces the result
// in a live preview so a bad fragment is visible before generating. Pure and side-effect free.
//
//   prompt   = [base.prefix, ...gen.prefix]  +  userText  +  [...gen.suffix, base.suffix]
//   negative = userNegative + every stacked general's negativePrompt (tags concat cleanly)
//   resolution = base.resolution if set, else the last stacked general's aspect → nearest
//                supported resolution (needs resolutionOptions, the active model's menu)
//   count      = base.count if set, else the last stacked general's count
//
// resolution/count are returned as null when nothing in the stack sets them, so the caller
// keeps the studio's own value. The base model preset's fragments are ALWAYS included so the
// preview equals what a client-authoritative generation sends (the server skips its fold).
export function composePreset({
  base = null,
  generalStack = [],
  userText = "",
  userNegative = "",
  resolutionOptions = [],
} = {}) {
  const stack = Array.isArray(generalStack) ? generalStack.filter(Boolean) : [];
  const prepends = [trimmedFragment(base, "prefix"), ...stack.map((preset) => trimmedFragment(preset, "prefix"))].filter(
    Boolean,
  );
  const appends = [...stack.map((preset) => trimmedFragment(preset, "suffix")), trimmedFragment(base, "suffix")].filter(
    Boolean,
  );
  const trimmedUser = String(userText ?? "").trim();
  const prompt = [...prepends, ...(trimmedUser ? [trimmedUser] : []), ...appends].join(", ");

  const negativePrompt = [
    String(userNegative ?? "").trim(),
    ...stack.map((preset) => String(preset?.defaults?.negativePrompt ?? "").trim()),
  ]
    .filter(Boolean)
    .join(", ");

  // aspect: the last stacked general that declares one wins.
  let aspect = null;
  for (const preset of stack) {
    const value = preset?.defaults?.aspect;
    if (typeof value === "string" && ASPECT_RATIO_RE.test(value)) {
      aspect = value;
    }
  }
  const baseResolution =
    typeof base?.defaults?.resolution === "string" && /^[0-9]+x[0-9]+$/.test(base.defaults.resolution)
      ? base.defaults.resolution
      : null;
  let resolution = baseResolution;
  if (!resolution && aspect && Array.isArray(resolutionOptions) && resolutionOptions.length) {
    const [width, height] = aspect.split(":").map(Number);
    resolution = pickClosestResolution(width, height, resolutionOptions.map(String));
  }

  // count: base preset's if set, else the last stacked general that declares one.
  let count = Number.isFinite(Number(base?.defaults?.count)) ? Number(base.defaults.count) : null;
  if (count === null) {
    for (const preset of stack) {
      const value = preset?.defaults?.count;
      if (Number.isFinite(Number(value))) {
        count = Number(value);
      }
    }
  }

  return { prompt, negativePrompt, aspect, resolution, count };
}

export function presetValidation(preset, loras, model) {
  const details = presetLoraDetails(preset, loras);
  const missing = details.filter((lora) => lora.missing).map((lora) => lora.id);
  const incompatible = details
    .filter((detail) => {
      const lora = loras.find((item) => item.id === detail.id);
      return lora && !loraMatchesModel(lora, model);
    })
    .map((lora) => lora.id);
  return {
    missing,
    incompatible,
    ok: missing.length === 0 && incompatible.length === 0,
  };
}

// What gates Save in the Preset Manager, in the app-wide vocabulary (epic 10644,
// sc-10651). Replaces the local saveRequirement/saveError split and the flatten-only
// presetValidationMessage — name and model are silent requirements (the empty fields show
// them); a read-only built-in, broken default values, and the preset's own LoRA problems
// are surfaced errors. The read-only case short-circuits: a locked form's other checks are
// moot.
//
// `valueErrors` are the out-of-range / out-of-menu default values from defaultValueErrors
// (sc-10589) — pre-formatted message strings, one error each.
export function presetSaveValidation({ editable, name, model, kind }, { validation, valueErrors = [] } = {}) {
  const issues = [];
  if (!editable) {
    issues.push(issue.error(null, "Built-in presets are read-only. Duplicate it to make an editable copy."));
    return issues;
  }
  if (!name?.trim()) {
    issues.push(issue.requirement("name", "Name is required."));
  }
  // General (model-agnostic) presets have no model to require — they layer prompt
  // fragments onto whatever model the Studio is on (epic 11949).
  if (kind !== "general" && !model) {
    issues.push(issue.requirement("model", "Choose a model before saving."));
  }
  for (const message of valueErrors) {
    issues.push(issue.error(null, message));
  }
  const missing = validation?.missing ?? [];
  const incompatible = validation?.incompatible ?? [];
  if (missing.length) {
    issues.push(
      issue.error(
        null,
        `Save blocked: ${missing.join(", ")} ${missing.length === 1 ? "has" : "have"} not finished importing. Wait for imports to finish.`,
      ),
    );
  }
  if (incompatible.length) {
    issues.push(
      issue.error(
        null,
        `Save blocked: ${incompatible.join(", ")} ${incompatible.length === 1 ? "is" : "are"} not compatible with the selected model. Remove incompatible LoRAs or choose a matching model.`,
      ),
    );
  }
  return issues;
}

// ── Studio "Save as Preset" round-trip helpers ───────────────────────────────
// The Image/Video studios snapshot their current working state into a recipe
// preset and restore it on apply. These helpers keep that round-trip in one
// tested place so both studios stay thin.

// Slugify a preset name into a valid recipe-preset id (lowercase letters,
// digits, dash, underscore). Mirrors the backend's slugify_preset_id so the id
// the client previews matches what the server stores.
export function slugifyPresetId(value) {
  const id = String(value ?? "").trim()
    .replace(/[^a-zA-Z0-9]+/g, "_").toLowerCase().replace(/^_+|_+$/g, "");
  return !id || id === "lora" ? "preset" : id;
}

// Map an active studio mode to the recipe workflow it persists under. Inverts
// defaultModesByWorkflow, so character_image folds into text_to_image (the only
// workflow whose modes include it).
export function workflowForMode(mode) {
  for (const [workflow, modes] of Object.entries(defaultModesByWorkflow)) {
    if (modes.includes(mode)) {
      return workflow;
    }
  }
  return mode;
}

// True when `name` collides with an existing preset by case-insensitive name or
// by slugged id — the two ways the backend rejects a duplicate. Powers a friendly
// client-side check before POSTing.
export function presetNameTaken(name, presets = []) {
  const trimmed = String(name ?? "").trim().toLowerCase();
  if (!trimmed) {
    return false;
  }
  const id = slugifyPresetId(name);
  return presets.some((preset) => {
    const presetName = String(preset?.name ?? "").trim().toLowerCase();
    return presetName === trimmed || (Boolean(id) && preset?.id === id);
  });
}

// Coerce a possibly-stringy numeric input ("30", 4.5) to a finite number, or
// undefined when blank or non-numeric — so cleanPresetDefaults drops it and the
// stored default stays a real number the backend can range-check.
export function finiteNumberOrUndefined(value) {
  if (value === "" || value === null || value === undefined) {
    return undefined;
  }
  const parsed = Number(value);
  return Number.isFinite(parsed) ? parsed : undefined;
}

// Drop keys whose value is null, undefined, or an empty string (the studios'
// "use the model default" sentinel). Numbers (including 0) and booleans survive
// so 0-valued knobs and `false` toggles round-trip intact.
export function cleanPresetDefaults(defaults = {}) {
  const cleaned = {};
  for (const [key, value] of Object.entries(defaults)) {
    if (value === null || value === undefined || value === "") {
      continue;
    }
    cleaned[key] = value;
  }
  return cleaned;
}

// Build the createPreset payload from a studio's current state. `defaults` is the
// raw snapshot of visible knobs (including the literal `prompt`); callers must
// never include the seed. Top-level model/workflow/loras carry the fields the
// backend validates (model<->workflow capability, lora<->model compatibility).
export function buildStudioPresetPayload({ name, scope = "project", mode, model, loras = [], defaults = {} }) {
  const workflow = workflowForMode(mode);
  return {
    id: slugifyPresetId(name),
    name: String(name ?? "").trim(),
    scope,
    workflow,
    modes: workflowModes(workflow),
    model,
    loras: loras.map((lora) => ({
      id: lora.id,
      weight: Number.isFinite(Number(lora.weight)) ? Number(lora.weight) : loraWeight(lora),
    })),
    defaults: cleanPresetDefaults(defaults),
  };
}

// Apply one preset-default value through the remember/restore snapshot machinery
// so switching back to None (or another preset) restores the user's prior value.
// Generalizes the inline pattern the studios already use for count/resolution.
export function applyPresetDefault(snapshots, key, setter, value) {
  setter((current) => {
    rememberPresetDefault(snapshots, key, current, value);
    return value;
  });
}
