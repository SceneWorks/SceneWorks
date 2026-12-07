// Pure dataset helpers for the Training Studio (sc-4199). Extracted verbatim
// from TrainingStudio.jsx: dataset summaries, selection-key derivation, the
// owned-asset/asset-id normalizers, dataset-health math, and the save payload
// builder. No React, no app state — just data shaping over dataset records.

import { maxReferencesForModel } from "../imageReferenceLimits.js";
import { issue } from "../validation/issues.js";
import { itemSplit } from "./irisCurricula.js";
import { datasetItemProjectPath } from "./datasetPaths.js";
export { datasetItemProjectPath };

export function imageAssetName(asset) {
  const path = asset?.file?.path ?? asset?.path ?? asset?.displayName ?? asset?.id ?? "asset";
  return String(path).replaceAll("\\", "/").split("/").pop() || "asset";
}

// The name a dataset card shows: the item's display name, else its file name (SW-7471). A
// dataset-owned item's stored path is a generated `images/item_0010.png`, never the visible name.
export function assetDisplayName(asset) {
  return asset?.displayName ?? imageAssetName(asset);
}

export function datasetItemCount(dataset) {
  const value = Number(dataset.itemCount ?? dataset.items?.length ?? 0);
  return Number.isFinite(value) ? value : 0;
}

export function captionText(item) {
  return String(item?.caption?.text ?? "").trim();
}

export function datasetItemSelectionKey(dataset, item, index = 0) {
  return item?.assetId || `dataset-item:${dataset?.id ?? "draft"}:${item?.id ?? index}`;
}

// Human label for a caption draft's source (sc-2025), shared by the caption card and the large
// viewer's dataset panel so the two never disagree. An auto caption made in a non-default mode
// (sc-24829) names that mode. It lives here because both already import this module: a separate
// module would become its own chunk and grow the initial bundle's preload map.
const captionModeLabels = { subjectOnly: "subject only", triggerOnly: "trigger words" };

export function captionSourceLabel(source, mode) {
  if (source === "imported") return "Imported";
  if (source === "auto") return captionModeLabels[mode] ? `Auto · ${captionModeLabels[mode]}` : "Auto";
  return "Manual";
}

// Caption edit state keyed by selection id (sc-2025): the single source of
// truth for the unified caption cards, seeded from the saved dataset items and
// updated as the user edits or imports captions.
export function captionDraftsFromDataset(dataset) {
  const map = {};
  (dataset?.items ?? []).forEach((item, index) => {
    map[datasetItemSelectionKey(dataset, item, index)] = {
      text: item.caption?.text ?? "",
      source: item.caption?.source ?? "manual",
      // The auto-caption mode (sc-24829) rides the draft so a save keeps it; a manual edit
      // replaces the draft without one.
      ...(item.caption?.mode ? { mode: item.caption.mode } : {}),
    };
  });
  return map;
}

// The synthetic dataset-owned asset for one stored image (an item, or an edit-pair reference) under
// its selection key `id` — null when the catalog has that asset, or the image has no stored path.
function datasetOwnedAsset(dataset, projectId, catalogIds, source, id) {
  const path = datasetItemProjectPath(dataset, source);
  if (catalogIds.has(id) || !path) {
    return null;
  }
  return {
    id,
    assetId: source.assetId ?? null,
    datasetOwned: true,
    projectId,
    type: dataset.modality === "video" ? "video" : "image",
    displayName: assetDisplayName(source),
    file: {
      path,
      mimeType: dataset.modality === "video" ? "video/mp4" : `image/${String(path).split(".").pop() || "png"}`,
      width: source.width ?? null,
      height: source.height ?? null,
    },
  };
}

export function datasetOwnedAssets(dataset, projectId, catalogAssets = []) {
  const catalogIds = new Set(catalogAssets.map((asset) => asset.id));
  return (dataset?.items ?? [])
    .map((item, index) =>
      datasetOwnedAsset(dataset, projectId, catalogIds, item, datasetItemSelectionKey(dataset, item, index)),
    )
    .filter(Boolean);
}

// Source pickers use the saved dataset file, which may have been cropped or otherwise
// edited since its original library asset was copied into the dataset. Give each stored
// item its own key so the same original in two datasets cannot alias different files.
export function datasetPickerAssets(dataset, projectId, catalogAssets = []) {
  const catalog = new Map(catalogAssets.map((asset) => [asset.id, asset]));
  const noCatalogIds = new Set();
  return (dataset?.items ?? []).map((item, index) => {
    if (!item.path) return catalog.get(item.assetId) ?? null;
    const id = datasetItemSelectionKey(dataset, { ...item, assetId: null }, index);
    return datasetOwnedAsset(dataset, projectId, noCatalogIds, item, id);
  }).filter(Boolean);
}

export function normalizeDatasetAssetIds(dataset, catalogAssets = []) {
  const catalogIds = new Set(catalogAssets.map((asset) => asset.id));
  return (dataset?.items ?? [])
    .map((item, index) => {
      if (item.assetId && catalogIds.has(item.assetId)) {
        return item.assetId;
      }
      return datasetItemSelectionKey(dataset, item, index);
    })
    .filter(Boolean);
}

// Map the readiness report's duplicate item ids (server item ids) to the selection keys to drop, and
// return the dataset's selection with those removed (sc-6539 one-tap dedupe). Pure so the mutating
// apply path is testable without rendering the studio: callers pass the freshly-saved dataset (for a
// stable id→key mapping) and its current selection. `removedCount` is the number actually matched —
// 0 when the plan's ids are no longer present, so the caller can skip a no-op write.
export function selectionAfterDuplicateRemoval({ dataset, currentSelection = [], removeIds = [] }) {
  const removeSet = new Set(removeIds);
  const removeKeys = new Set();
  (dataset?.items ?? []).forEach((item, index) => {
    if (removeSet.has(item.id)) {
      removeKeys.add(datasetItemSelectionKey(dataset, item, index));
    }
  });
  return {
    nextSelection: (currentSelection ?? []).filter((key) => !removeKeys.has(key)),
    removedCount: removeKeys.size,
  };
}

// Filenames collide case-insensitively: the duplicate-filename count and the Duplicate names filter
// share this key so they agree on what a collision is. The key is a file name (SW-7471): for a
// dataset's own items and fresh uploads that is the display name (the original file name; their
// stored paths are generated, e.g. `images/item_0010.png`), so two cards that both read
// `teahouse.png` collide. A Library asset keeps its file's base name: its display name is a prompt
// excerpt, which repeated generations share without being duplicate files.
function filenameKey(asset) {
  const name = asset?.datasetOwned || asset?.datasetOnly ? assetDisplayName(asset) : imageAssetName(asset);
  return name.toLowerCase();
}

// Ids of every member whose filename collides with another member's — all the copies, where
// `datasetHealth().duplicateFilenames` counts only the extras. Drives the Duplicate names filter.
export function duplicateFilenameAssetIds(assets) {
  const idsByName = new Map();
  for (const asset of assets ?? []) {
    const key = filenameKey(asset);
    idsByName.set(key, [...(idsByName.get(key) ?? []), asset.id]);
  }
  return new Set([...idsByName.values()].filter((ids) => ids.length > 1).flat());
}

export function datasetHealth({ activeDataset, imageAssets, selectedAssetIds }) {
  const assetsById = new Map(imageAssets.map((asset) => [asset.id, asset]));
  const selectedAssets = selectedAssetIds.map((id) => assetsById.get(id)).filter(Boolean);
  const missingAssets = selectedAssetIds.filter((id) => !assetsById.has(id)).length;
  const disabledItems = selectedAssets.filter((asset) => asset.status?.rejected || asset.status?.trashed).length + missingAssets;
  const names = selectedAssets.map(filenameKey);
  const duplicateFilenames = names.filter((name, index) => names.indexOf(name) !== index).length;
  const captionsByAssetId = new Map(
    (activeDataset?.items ?? []).map((item, index) => [datasetItemSelectionKey(activeDataset, item, index), captionText(item)]),
  );
  const missingCaptions = selectedAssetIds.filter((id) => !captionsByAssetId.get(id)).length;
  const valid = selectedAssetIds.length > 0 && disabledItems === 0;

  return {
    disabledItems,
    duplicateFilenames,
    itemCount: selectedAssetIds.length,
    missingCaptions,
    valid,
  };
}

// What gates Save on the dataset editor, in the app-wide vocabulary (epic 10644). The
// `health` counts (missing captions, duplicate filenames) are deliberately NOT issues:
// they're advisory in nature but the DatasetHealth grid already renders them as counts,
// so a chip would just repeat what the grid shows. This rule set carries only what
// blocks Save.
//
// A missing name is a `requirement` — the empty field speaks for itself. Empty datasets
// are valid because Parquet import needs a persisted destination before it can materialize
// images. `disabledItems` is the one real `error`: assets that went unavailable after
// they were selected.
export function datasetSaveValidation({ name, selectedAssetIds }, { health } = {}) {
  const issues = [];
  if (!name?.trim()) {
    issues.push(issue.requirement("datasetName", "Name the dataset"));
  }
  if (selectedAssetIds?.length && health?.disabledItems > 0) {
    const n = health.disabledItems;
    issues.push(
      issue.error(
        null,
        `Remove ${n} unavailable image${n === 1 ? "" : "s"} — ${n === 1 ? "it has" : "they have"} been rejected, trashed, or deleted`,
      ),
    );
  }
  return issues;
}

function datasetItemExtras(item) {
  if (!item) return {};
  const extra = { ...item };
  for (const key of [
    "id", "assetId", "path", "displayName", "caption", "controlImagePath", "width", "height",
    "contentHash", "tier0Scalars", "qualityAck", "addedAt",
    // The edit-pair reference list is rebuilt from the draft on every save (sc-24161); a stale
    // copy of the stored one must never ride along and override it.
    "references",
  ]) {
    delete extra[key];
  }
  return extra;
}

// `namedCaptionsById` (sc-25685): per-item named captions (`{ field: text }`) freshly imported from
// `.json` sidecars, keyed by selection id. A saved item keeps its stored `captions` through
// `datasetItemExtras`; an imported map replaces it.
export function datasetPayload({
  activeDataset,
  assetsById,
  associatedCharacterId,
  captionDraftById = {},
  namedCaptionsById = {},
  holdoutById = {},
  referenceDraftById = {},
  name,
  selectedAssetIds,
}) {
  const itemsByAssetId = new Map(
    (activeDataset?.items ?? []).map((item, index) => [datasetItemSelectionKey(activeDataset, item, index), item]),
  );
  return {
    name: name.trim(),
    modality: activeDataset?.modality ?? "image",
    // sc-2022: associate the dataset with a character when one is set (created
    // from a character's images, or images imported from the Character tab).
    ...(associatedCharacterId ? { characterId: associatedCharacterId } : {}),
    items: selectedAssetIds
      .map((selectionId) => {
        const asset = assetsById.get(selectionId);
        if (!asset) {
          return null;
        }
        const previous = itemsByAssetId.get(selectionId);
        const draft = captionDraftById[selectionId];
        let caption;
        if (draft && (String(draft.text ?? "").length || draft.source)) {
          caption = {
            text: draft.text ?? "",
            source: draft.source ?? "manual",
            triggerWords: previous?.caption?.triggerWords ?? [],
            ...(draft.mode ? { mode: draft.mode } : {}),
          };
        } else if (previous?.caption) {
          caption = {
            text: previous.caption.text ?? "",
            source: previous.caption.source ?? "manual",
            triggerWords: previous.caption.triggerWords ?? [],
            ...(previous.caption.mode ? { mode: previous.caption.mode } : {}),
          };
        }
        const source = asset.datasetOwned || asset.datasetOnly ? { path: asset.file?.path } : { assetId: asset.id };
        // Instruction-edit pairs (sc-24161): the ORDERED references, each sent with the same source
        // contract as an item (library assetId, else the project-relative path of a dataset-owned or
        // freshly uploaded image). Order is kept verbatim — the engine numbers the references — so a
        // key that does not resolve is still sent (by id) rather than dropped: the server refuses the
        // save instead of deleting the stored file and renumbering the references after it.
        const references = (referenceDraftById[selectionId] ?? []).map((referenceId) => {
          const reference = assetsById.get(referenceId);
          if (!reference) return { assetId: referenceId };
          return {
            ...(reference.datasetOwned || reference.datasetOnly
              ? { path: reference.file?.path }
              : { assetId: reference.id }),
            displayName: assetDisplayName(reference),
          };
        });
        return {
          ...datasetItemExtras(previous),
          ...(previous?.id ? { id: previous.id } : {}),
          ...(previous?.controlImagePath ? { controlImagePath: previous.controlImagePath } : {}),
          ...source,
          displayName: assetDisplayName(asset),
          caption,
          ...(namedCaptionsById[selectionId] && Object.keys(namedCaptionsById[selectionId]).length
            ? { captions: namedCaptionsById[selectionId] }
            : {}),
          // sc-25689: the Iris holdout flag (validation-only item), edited or kept from the saved item.
          ...(itemSplit(holdoutById, selectionId, previous) ? { split: itemSplit(holdoutById, selectionId, previous) } : {}),
          ...(references.length ? { references } : {}),
        };
      })
      .filter(Boolean),
  };
}

// SW-7468: the item fields the immediate per-item extras actions change on the server — the LTX
// prepared bundle (upload / remove) and the Iris depth and restoration sidecars (attach / remove).
const ITEM_EXTRA_FIELDS = [
  "ltxPreparedBundlePath", "ltxPreparedBundleSize", "ltxPreparedBundleSha256", "irisDepth", "irisDegradedImage",
];
const itemExtrasMerges = new WeakSet();

// The dataset an immediate per-item extras action answered, folded into the editor's dataset: only
// that item's extras fields and the dataset version/updatedAt change, so unsaved caption, selection
// and reference drafts survive, and the next save neither brings a removed extra back nor carries an
// old version. An answer for another dataset (or an item it no longer has) leaves `current` as is.
export function mergeDatasetItemExtras(current, answered, itemId) {
  if (!current || !answered || current.id !== answered.id) return current;
  const source = (answered.items ?? []).find((item) => item.id === itemId);
  if (!source || !(current.items ?? []).some((item) => item.id === itemId)) return current;
  const merged = {
    ...current,
    version: answered.version ?? current.version,
    updatedAt: answered.updatedAt ?? current.updatedAt,
    items: current.items.map((item) => {
      if (item.id !== itemId) return item;
      const next = { ...item };
      for (const field of ITEM_EXTRA_FIELDS) {
        if (field in source) next[field] = source[field];
        else delete next[field];
      }
      return next;
    }),
  };
  itemExtrasMerges.add(merged);
  return merged;
}

// Whether `dataset` came from `mergeDatasetItemExtras` — the editor keeps its drafts for it.
export function isDatasetItemExtrasMerge(dataset) {
  return Boolean(dataset) && itemExtrasMerges.has(dataset);
}

// Keep background caption results when saving an unrelated edit from a stale editor.
// Explicit local caption edits (including clearing a caption) still take precedence.
export function preserveUneditedDatasetCaptions(payload, baseline) {
  const before = new Map((baseline?.items ?? []).map((item) => [item.id, item]));
  const captionValue = (caption) => JSON.stringify([
    caption?.text ?? "",
    caption?.source ?? "manual",
    caption?.triggerWords ?? [],
    caption?.mode ?? null,
  ]);
  return {
    ...payload,
    preserveCaptionItemIds: payload.items.filter((item) => {
      const original = before.get(item.id);
      return original && captionValue(item.caption) === captionValue(original.caption);
    }).map((item) => item.id),
  };
}

// ---------------------------------------------------------------------------------------------
// Instruction-edit pairs (sc-24161, epic 24107). An edit-pair dataset item is the item image (the
// edit TARGET) + its caption (the edit INSTRUCTION) + 1..N ORDERED reference images, stored on the
// server item as `references: [{ assetId?, path, displayName? }]` in the order given.
// ---------------------------------------------------------------------------------------------

// The selection key the studio tracks a stored reference under: its library asset id when it has
// one, else a synthetic key. Deliberately catalog-independent (like `datasetItemSelectionKey`): a
// key seeded before the catalog loaded, or held across an asset's deletion, must keep resolving.
export function datasetReferenceKey(dataset, item, index, reference) {
  return reference?.assetId || `dataset-ref:${dataset?.id ?? "draft"}:${item?.id ?? "item"}:${index}`;
}

// Ordered reference drafts keyed by item selection id, seeded from the saved dataset.
export function referenceDraftsFromDataset(dataset) {
  const map = {};
  (dataset?.items ?? []).forEach((item, itemIndex) => {
    const references = Array.isArray(item?.references) ? item.references : [];
    if (!references.length) return;
    map[datasetItemSelectionKey(dataset, item, itemIndex)] = references.map((reference, index) =>
      datasetReferenceKey(dataset, item, index, reference),
    );
  });
  return map;
}

// Synthetic dataset-owned assets, under the same key, for stored references that are not (or no
// longer) catalog assets, so the editor can render and re-send them (their project-relative path
// re-materializes on save).
export function datasetReferenceAssets(dataset, projectId, catalogAssets = []) {
  const catalogIds = new Set(catalogAssets.map((asset) => asset.id));
  return (dataset?.items ?? [])
    .flatMap((item) =>
      (Array.isArray(item?.references) ? item.references : []).map((reference, index) =>
        datasetOwnedAsset(dataset, projectId, catalogIds, reference, datasetReferenceKey(dataset, item, index, reference)),
      ),
    )
    .filter(Boolean);
}

// Whether two ordered reference drafts differ for any of the given selection ids.
export function referenceDraftsDiffer(current = {}, saved = {}, selectionIds = []) {
  return selectionIds.some(
    (id) => JSON.stringify(current[id] ?? []) !== JSON.stringify(saved[id] ?? []),
  );
}

// How many ordered references one edit-pair item may carry for a training target, or 0 when the
// target cannot train edit pairs. The target declares its cap (`limits.maxReferenceImages`, the
// Rust-owned contract the API enforces) and the base MODEL declares its own
// (`limits.maxReferenceAssets`, the render-side cap the Image Editor reads); the UI takes the lower
// of the two, so it can never offer more references than either side accepts. Qwen Image 2.1: 10.
export function trainingTargetReferenceCap(target, models = []) {
  const declared = Number(target?.limits?.maxReferenceImages);
  if (!Number.isInteger(declared) || declared <= 0) {
    return 0;
  }
  const model = (models ?? []).find((entry) => entry?.id === target?.baseModel);
  return Math.min(declared, maxReferencesForModel(model, declared));
}

// The largest per-item reference count any available training target accepts — what the dataset
// editor (which is target-agnostic until a run picks one) lets an item carry. 0 hides the editor's
// edit-pair affordances entirely.
export function datasetReferenceCap(targets = [], models = []) {
  return (targets ?? []).reduce(
    (cap, target) => Math.max(cap, trainingTargetReferenceCap(target, models)),
    0,
  );
}

// Append picked references to an item's ordered list: de-duplicated, never the item's own image,
// and never past `cap`. Returns the next list plus how many picks did not fit.
export function appendReferences(current = [], picked = [], { cap = 0, itemId = "" } = {}) {
  const next = [...current];
  let dropped = 0;
  for (const id of picked ?? []) {
    if (!id || id === itemId || next.includes(id)) continue;
    if (next.length >= cap) {
      dropped += 1;
      continue;
    }
    next.push(id);
  }
  return { next, dropped };
}

// The edit-pair dataset-shape issues for a training target, mirroring the API's plan-time floor
// (`validate_dataset_shape_for_target`) so Start training is held with the same reasons the server
// would refuse with. `cap` is the target's effective reference cap (0 = not an edit target).
export function editPairDatasetIssues(dataset, target, cap) {
  const items = dataset?.items ?? [];
  if (!target || !items.length) return [];
  const label = target.ui?.label ?? target.name ?? target.id;
  const name = (item) => item?.displayName || item?.id || "an item";
  const count = (item) => item?.references?.length ?? 0;
  if (!cap) {
    const editItem = items.find((item) => count(item) > 0);
    return editItem
      ? [
          issue.error(
            "target",
            `${label} rejects references on “${name(editItem)}”.`,
          ),
        ]
      : [];
  }
  const issues = [];
  let bare;
  let over;
  let both;
  let blank;
  for (const item of items) {
    const references = count(item);
    if (!references) bare ??= item;
    if (references > cap) over ??= item;
    if (references && item?.controlImagePath) both ??= item;
    if (references && !captionText(item)) blank ??= item;
  }
  if (bare) {
    issues.push(
      issue.error(
        "dataset",
        `“${name(bare)}” needs a ${label} reference.`,
      ),
    );
  }
  if (over) {
    issues.push(
      issue.error(
        "dataset",
        `“${name(over)}” exceeds ${label}'s limit of ${cap}.`,
      ),
    );
  }
  if (both) {
    issues.push(
      issue.error(
        "dataset",
        `“${name(both)}” mixes reference and control inputs.`,
      ),
    );
  }
  if (blank) {
    issues.push(issue.error("dataset", `“${name(blank)}” needs instructions.`));
  }
  return issues;
}
