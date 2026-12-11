import { submitJobRequest } from "./api/jobs.js";
import { loadImage } from "./imageDimensions.js";
import React, { useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { normalizeTagInput, parseAssetTags } from "./assetTags.js";

import {
  batchEligibleAssets,
  batchItemStatusForItem,
  buildBatchJob,
  summarizeBatchProgress,
} from "./batchOps.js";
import { terminalStatuses } from "./constants.js";
import { upscaledFromAssetId } from "./assetVariants.js";
import { assetSupportsCharacterLink } from "./components/assetPanels.jsx";
import { assetCanRenderAsImage, assetIsHdrSource, assetNativeSize, assetUrl, isDepthAsset } from "./components/assetMedia.jsx";
import { Modal } from "./components/Modal.jsx";
import { lazyInteraction } from "./components/LazyScreen.jsx";
import { useAppContextOptional } from "./context/AppContext.js";
import { detailCapableModels, editCapableModels } from "./imageJobs.js";
import { DEFAULT_CAPABILITIES } from "./modelEligibility.js";
import { availableUpscaleEngines as upscaleEnginesForPlatform } from "./upscaleEngines.js";
import { defaultDepthModel as defaultDepthModelFor, depthAvailability as depthAvailabilityFor } from "./depthJobs.js";

const BatchOperationsPanel = lazyInteraction(
  () => import("./components/BatchOperationsPanel.jsx"),
  "BatchOperationsPanel",
  "Batch operations",
);

// Sentinel "Move" target (sc-8341): selecting it promotes the assets into the Main Asset
// Library (a true move) instead of linking them to a character. Namespaced so it can't
// collide with a real character id.
export const LIBRARY_MOVE_TARGET = "__sceneworks_library__";

// "Move" targets for a training dataset carry this prefix before the dataset id, so a dataset
// can never be mistaken for a character (or the Library sentinel) with the same id.
const DATASET_MOVE_TARGET_PREFIX = "__sceneworks_dataset__:";

export function datasetMoveTarget(datasetId) {
  return `${DATASET_MOVE_TARGET_PREFIX}${datasetId}`;
}

function datasetIdFromMoveTarget(target) {
  return typeof target === "string" && target.startsWith(DATASET_MOVE_TARGET_PREFIX)
    ? target.slice(DATASET_MOVE_TARGET_PREFIX.length)
    : null;
}

// A library image a training dataset can take: the dataset stores its own copy of the image file,
// so vectors (an SVG source), depth maps (a raw .npy) and a dataset's own images surfaced in the
// catalog are not candidates.
export function assetCanJoinDataset(asset) {
  return assetCanRenderAsImage(asset) && !isDepthAsset(asset) && asset?.origin !== "dataset_source";
}

function moveFailureMessage(reason) {
  const message = reason && typeof reason === "object" ? reason.message : reason;
  if (typeof message === "string" && message) return message;
  if (typeof message === "number" || typeof message === "boolean" || typeof message === "bigint" || typeof message === "symbol") {
    return String(message);
  }
  return "Could not move this asset.";
}

// Shared multi-asset batch selection (sc-6112) — selection state, the upscale/detail/edit
// fan-out, and bulk tagging / Discard / Move actions. Lifted out of LibraryScreen so
// the Assets page and the Character Assets page drive the identical toolbar from one source.
// The hook owns the selection; callers wire `selectedAssetIds`/`toggleSelect` into their grid
// and render <AssetSelectionBar batch={…}/> + <AssetBatchModal batch={…}/>.
export function useAssetBatch({ selectionScope } = {}) {
  // Read the app context optionally: the toolbar should stay inert (not crash) when a host
  // component is rendered in isolation without any provider (e.g. unit tests). The app
  // renders the split AppStaticContext/AppLiveContext providers (not the legacy combined
  // <AppContext.Provider>), so we read the merged view across both — useContext(AppContext)
  // alone would resolve to null in the real app and blank the toolbar. `jobs` is a live
  // field, so this still (correctly) re-renders the toolbar on job ticks.
  const {
    activeProject,
    assets = [],
    jobs = [],
    imageModels = [],
    // Full catalog incl. utility entries: the Iris restoration engine is offered only once its own
    // `iris_3b_restore` task is installed (sc-25683).
    models = [],
    characters = [],
    trainingDatasets = [],
    appendTrainingDatasetItems,
    deleteAsset,
    moveAssetToCharacter,
    moveAssetToLibrary,
    updateAssetTags,
    token = "",
    requestedGpu = "auto",
    macCapabilities = DEFAULT_CAPABILITIES,
  } = useAppContextOptional() ?? {};

  const [selectedAssetIds, setSelectedAssetIds] = useState(() => new Set());
  const [batchOpen, setBatchOpen] = useState(false);
  // The op the panel opens on (sc-25682: a single-asset "Estimate depth" action opens the panel on
  // the depth op with just that asset selected). null = the panel's own default.
  const [batchInitialOp, setBatchInitialOp] = useState(null);
  // While/after a batch runs: { op, items: [{ asset, jobId }], submitting }.
  const [batch, setBatch] = useState(null);
  const batchObservedJobsRef = useRef(new Map());
  // Bulk Discard / Move-to-character on the current selection. `bulkAction` gates the
  // buttons while a fan-out is in flight; `moveOpen` reveals the inline character picker.
  const [bulkAction, setBulkAction] = useState(null);
  // A failed move must remain visible until the user clears the selection or dismisses it;
  // a later successful move must never rewrite that truthful outcome as total success.
  const [moveOutcome, setMoveOutcome] = useState(null);
  const moveOutcomeEpochRef = useRef(0);
  const selectionEpochsRef = useRef(new Map());
  // When a discard selection contains folded upscales, hold the pending choice here:
  // { targets: Asset[] (the selection snapshot), sources: Asset[] (their source originals) }.
  // Non-null drives the DiscardUpscaledDialog; the user picks both / upscaled-only / cancel.
  const [discardPrompt, setDiscardPrompt] = useState(null);
  const [moveOpen, setMoveOpen] = useState(false);
  const [moveCharacterId, setMoveCharacterId] = useState("");
  const [tagOpen, setTagOpen] = useState(false);
  const [tagDraft, setTagDraft] = useState("");
  const [tagOutcome, setTagOutcome] = useState(null);
  const tagOutcomeEpochRef = useRef(0);

  // Character/collection and project switches must never carry hidden selections
  // into the next gallery. Invalidate results from requests already in flight too.
  useLayoutEffect(() => {
    setSelectedAssetIds(new Set());
    setMoveOpen(false);
    setMoveOutcome(null);
    moveOutcomeEpochRef.current += 1;
    setDiscardPrompt(null);
    setTagOpen(false);
    setTagDraft("");
    setTagOutcome(null);
    tagOutcomeEpochRef.current += 1;
  }, [activeProject?.id, selectionScope]);

  // The current multi-selection, narrowed to the raster images a batch op can run on,
  // and the upscale engines this platform actually supports.
  const selectedAssetList = assets.filter((asset) => selectedAssetIds.has(asset.id));
  const eligibleSelected = batchEligibleAssets(selectedAssetList);
  const availableUpscaleEngines = upscaleEnginesForPlatform(macCapabilities, models);
  const editModels = editCapableModels(imageModels);
  const detailModels = detailCapableModels(imageModels);
  // Iris-3B depth (sc-25682): offered only with a native lane AND a complete task install.
  const depthAvailability = depthAvailabilityFor(models, macCapabilities);
  // The batch panel gates Run on the SELECTED depth model: a trained one needs no release install.
  const depthAvailabilityForModel = (irisModel) => depthAvailabilityFor(models, macCapabilities, irisModel ?? "");
  // Move targets a character's assets (true move, sc-10200) — NOT the character's
  // curated reference set — so only move-capable media counts.
  const availableCharacters = characters.filter((character) => !character?.archived);
  const movableSelected = selectedAssetList.filter(assetSupportsCharacterLink);
  // Image datasets are the other Move destination: the selected images are COPIED in (a dataset
  // keeps its own files), so they stay in the library. Archived datasets are not offered.
  const availableDatasets = appendTrainingDatasetItems
    ? trainingDatasets.filter((dataset) => (dataset?.modality ?? "image") === "image" && dataset?.status !== "archived")
    : [];
  const datasetEligibleSelected = selectedAssetList.filter(assetCanJoinDataset);
  const availableTags = useMemo(() => [...new Set(assets.flatMap((asset) => Array.isArray(asset.tags) ? asset.tags : []))].sort(), [assets]);

  // Per-item + aggregate progress for an in-flight/just-finished batch, read off the jobs feed.
  const batchItems = batch
    ? batch.items.map((item) => ({
        asset: item.asset,
        status: batchItemStatusForItem(item, jobs, batchObservedJobsRef.current),
        error: item.error ?? null,
      }))
    : null;
  const batchProgress = batch
    ? summarizeBatchProgress(batch.items, jobs, batchObservedJobsRef.current)
    : null;
  useEffect(() => {
    if (!batch) return;
    const batchJobIds = new Set(batch.items.map((item) => item.jobId).filter(Boolean));
    for (const job of jobs) {
      if (batchJobIds.has(job.id)) {
        const status =
          job.status === "completed"
            ? "completed"
            : terminalStatuses.has(job.status)
              ? "failed"
              : "observed";
        batchObservedJobsRef.current.set(job.id, status);
      }
    }
  }, [batch, jobs]);

  const toggleSelect = (id) =>
    setSelectedAssetIds((prev) => {
      const next = new Set(prev);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      selectionEpochsRef.current.set(id, (selectionEpochsRef.current.get(id) ?? 0) + 1);
      return next;
    });
  // Add every id in `ids` to the selection (union — never drops an existing pick), so a
  // "Select all" over the current result set stacks onto anything already chosen.
  const selectAll = (ids) =>
    setSelectedAssetIds((prev) => {
      const next = new Set(prev);
      for (const id of ids) {
        if (!next.has(id)) {
          next.add(id);
          selectionEpochsRef.current.set(id, (selectionEpochsRef.current.get(id) ?? 0) + 1);
        }
      }
      return next;
    });
  const clearSelection = () => {
    setSelectedAssetIds(new Set());
    setMoveOpen(false);
    moveOutcomeEpochRef.current += 1;
    setMoveOutcome(null);
    setTagOpen(false);
    setTagDraft("");
    tagOutcomeEpochRef.current += 1;
    setTagOutcome(null);
  };

  async function addTagsToSelected() {
    const additions = parseAssetTags(tagDraft);
    if (!additions.length || !selectedAssetList.length || !updateAssetTags || bulkAction) return;
    const targets = selectedAssetList;
    const epoch = tagOutcomeEpochRef.current;
    setBulkAction("tag");
    setTagOutcome(null);
    let succeeded = 0;
    const failures = [];
    try {
      // Save sequentially to bound requests on large selections. Each asset keeps
      // its own existing tags; retrying also skips tags already saved successfully.
      for (const asset of targets) {
        const existing = Array.isArray(asset.tags) ? asset.tags : [];
        const known = new Set(existing.map(normalizeTagInput));
        const missing = additions.filter((tag) => !known.has(tag));
        try {
          if (missing.length) {
            const updated = await updateAssetTags(asset, [...existing, ...missing], { throwOnError: true });
            if (!updated) throw new Error("Could not save tags.");
          }
          succeeded += 1;
        } catch (error) {
          failures.push({ asset, message: error?.message || "Could not save tags." });
        }
      }
      if (tagOutcomeEpochRef.current === epoch) {
        setTagOutcome({ succeeded, failures });
        if (!failures.length) {
          setTagDraft("");
          setTagOpen(false);
        }
      }
    } finally {
      setBulkAction(null);
    }
  }

  // Decode an asset's native pixel size (needed for an edit job — the worker fits the
  // source to width×height). Resolves null on a load failure so that item fails alone.
  function loadImageDims(asset) {
    // The server records the native size at import (including for OpenEXR, which `imagesize`
    // reads from the header) — prefer it. Decoding is the fallback for assets that predate it.
    const recorded = assetNativeSize(asset);
    if (recorded) {
      return Promise.resolve(recorded);
    }
    // An HDR source cannot be decoded here at all: no browser reads OpenEXR, and the paintable
    // derivative is bounded to 384px, so reading ITS naturalWidth would size the edit job from a
    // thumbnail. Resolving null surfaces the per-item "could not read dimensions" error instead of
    // silently submitting a downscaled job.
    if (assetIsHdrSource(asset)) {
      return Promise.resolve(null);
    }
    return loadImage(assetUrl(asset))
      .then((img) => ({ width: img.naturalWidth, height: img.naturalHeight }))
      .catch(() => null);
  }

  // Fan out one job per selected image (NOT one mega-job): each posts independently so
  // the worker processes them serially with its between-item cache release (sc-5567).
  async function runBatch(op, params) {
    if (!activeProject || !eligibleSelected.length) return;
    batchObservedJobsRef.current.clear();
    const targets = eligibleSelected;
    setBatch({ op, submitting: true, items: targets.map((asset) => ({ asset, jobId: null, pending: true })) });
    const items = [];
    for (const asset of targets) {
      try {
        let dims = null;
        if (op === "edit") {
          dims = await loadImageDims(asset);
          if (!dims) {
            items.push({ asset, jobId: null, error: "Could not read the source image dimensions." });
            continue;
          }
        }
        const { endpoint, body } = buildBatchJob({ op, asset, params, project: activeProject, requestedGpu, dims });
        const job = await submitJobRequest(endpoint, token, { method: "POST", body: JSON.stringify(body) });
        if (!job?.id) {
          throw new Error("The job response did not include an id.");
        }
        items.push({ asset, jobId: job.id });
      } catch (error) {
        items.push({ asset, jobId: null, error: error?.message || "Could not start this batch item." });
      }
    }
    setBatch({ op, submitting: false, items });
  }

  // Open the panel on `op` for exactly `ids` (a single-asset action from the detail panel).
  function openBatchWith(ids, op) {
    setSelectedAssetIds(new Set(ids));
    setBatchInitialOp(op);
    setBatchOpen(true);
  }

  function closeBatch() {
    setBatchOpen(false);
    setBatchInitialOp(null);
    // Closing after a run clears the spent selection + progress; cancelling the form keeps it.
    if (batch) {
      setBatch(null);
      clearSelection();
    }
  }

  // Send the current selection to the Trash (reversible — the backend just flags `trashed`).
  // Selected tiles are the folded upscale representatives (foldUpscaledAssetVariants keeps the
  // upscaled asset as the tile and hides its source original), so trashing the selection alone
  // leaves each source behind — the user then has to re-select everything. When any selected
  // tile is an upscale whose source original is still present, confirm first whether to also
  // discard those originals; a selection with no such tiles trashes immediately as before (sc-10340).
  async function discardSelected() {
    if (!selectedAssetList.length || bulkAction) return;
    const byId = new Map(assets.map((asset) => [asset.id, asset]));
    const sources = [];
    const seenSourceIds = new Set();
    for (const asset of selectedAssetList) {
      const sourceId = upscaledFromAssetId(asset);
      const source = sourceId ? byId.get(sourceId) : null;
      // deleteAsset only flags `trashed` (the asset stays in `assets`), so a source that was
      // already discarded on its own still resolves here — skip those (and missing ones):
      // there's nothing new to trash, and offering it would fire a redundant delete.
      if (source && !source.status?.trashed && !seenSourceIds.has(sourceId)) {
        seenSourceIds.add(sourceId);
        sources.push(source);
      }
    }
    if (sources.length) {
      // Snapshot the selection + resolved originals; DiscardUpscaledDialog drives the choice.
      setDiscardPrompt({ targets: selectedAssetList, sources });
      return;
    }
    await performDiscard(selectedAssetList, []);
  }

  // Trash `targets` plus any `sources`, de-duped by id (a source that is also directly
  // selected must not be deleted twice), then clear the selection.
  async function performDiscard(targets, sources) {
    if (bulkAction) return;
    setBulkAction("discard");
    try {
      const toDelete = new Map();
      for (const asset of targets) toDelete.set(asset.id, asset);
      for (const asset of sources) toDelete.set(asset.id, asset);
      for (const asset of toDelete.values()) {
        await deleteAsset?.(asset);
      }
      clearSelection();
    } finally {
      setBulkAction(null);
    }
  }

  // Resolve an open discard prompt: `includeSources` trashes the source originals too;
  // otherwise only the selected (upscaled) tiles are trashed.
  function resolveDiscardPrompt(includeSources) {
    const pending = discardPrompt;
    setDiscardPrompt(null);
    if (pending) {
      performDiscard(pending.targets, includeSources ? pending.sources : []);
    }
  }

  function cancelDiscard() {
    setDiscardPrompt(null);
  }

  // Fan out the move across every movable selection. Both targets are TRUE moves:
  // the Main Asset Library (sc-8341) or a character's assets (sc-10200 — the asset
  // leaves the Library and every other character; it is NOT added to the target's
  // curated "Approved set").
  async function moveSelectedToCharacter() {
    const datasetId = datasetIdFromMoveTarget(moveCharacterId);
    if (datasetId) {
      await addSelectedToDataset(datasetId);
      return;
    }
    if (!moveCharacterId || !movableSelected.length || bulkAction) return;
    const toLibrary = moveCharacterId === LIBRARY_MOVE_TARGET;
    if (toLibrary ? !moveAssetToLibrary : !moveAssetToCharacter) return;
    // Snapshot both targets and their selection epochs. Results can arrive in any order;
    // only remove targets that have not been reselected while the fan-out was in flight.
    const targets = movableSelected;
    const targetEpochs = new Map(targets.map((asset) => [asset.id, selectionEpochsRef.current.get(asset.id) ?? 0]));
    const moveOutcomeEpoch = moveOutcomeEpochRef.current;
    setBulkAction("move");
    try {
      const outcomes = await Promise.allSettled(
        targets.map((asset) => (toLibrary ? moveAssetToLibrary(asset) : moveAssetToCharacter(asset, moveCharacterId))),
      );
      const successfulIds = new Set();
      const failures = [];
      outcomes.forEach((outcome, index) => {
        if (outcome.status === "fulfilled") {
          successfulIds.add(targets[index].id);
        } else {
          failures.push({ asset: targets[index], message: moveFailureMessage(outcome.reason) });
        }
      });
      setSelectedAssetIds((current) => {
        const next = new Set(current);
        for (const id of successfulIds) {
          if (selectionEpochsRef.current.get(id) === targetEpochs.get(id)) next.delete(id);
        }
        return next;
      });
      setMoveOpen(false);
      if (failures.length && moveOutcomeEpochRef.current === moveOutcomeEpoch) {
        setMoveOutcome({ succeeded: successfulIds.size, failures });
      }
    } finally {
      setBulkAction(null);
    }
  }

  // Copy the selected images into a training dataset in ONE request: the server appends them after
  // the dataset's current items (all or nothing) and skips any image the dataset already holds.
  async function addSelectedToDataset(datasetId) {
    if (!datasetEligibleSelected.length || bulkAction || !appendTrainingDatasetItems) return;
    const targets = datasetEligibleSelected;
    const targetEpochs = new Map(targets.map((asset) => [asset.id, selectionEpochsRef.current.get(asset.id) ?? 0]));
    const moveOutcomeEpoch = moveOutcomeEpochRef.current;
    const datasetName = availableDatasets.find((dataset) => dataset.id === datasetId)?.name ?? "the dataset";
    setBulkAction("move");
    try {
      let result;
      try {
        result = await appendTrainingDatasetItems(datasetId, targets.map((asset) => asset.id));
      } catch (error) {
        if (moveOutcomeEpochRef.current === moveOutcomeEpoch) {
          setMoveOutcome({
            kind: "dataset",
            datasetName,
            succeeded: 0,
            skipped: 0,
            failures: targets.map((asset) => ({ asset, message: moveFailureMessage(error) })),
          });
        }
        return;
      }
      setSelectedAssetIds((current) => {
        const next = new Set(current);
        for (const asset of targets) {
          if (selectionEpochsRef.current.get(asset.id) === targetEpochs.get(asset.id)) next.delete(asset.id);
        }
        return next;
      });
      setMoveOpen(false);
      if (moveOutcomeEpochRef.current === moveOutcomeEpoch) {
        setMoveOutcome({
          kind: "dataset",
          datasetName,
          succeeded: result?.addedItemIds?.length ?? targets.length,
          skipped: result?.skippedAssetIds?.length ?? 0,
          failures: [],
        });
      }
    } finally {
      setBulkAction(null);
    }
  }

  return {
    selectedAssetIds,
    toggleSelect,
    selectAll,
    clearSelection,
    selectedAssetList,
    eligibleSelected,
    movableSelected,
    availableCharacters,
    availableDatasets,
    datasetEligibleSelected,
    batchOpen,
    setBatchOpen,
    batchInitialOp,
    openBatchWith,
    batch,
    batchItems,
    batchProgress,
    runBatch,
    closeBatch,
    bulkAction,
    tagOpen,
    setTagOpen,
    tagDraft,
    setTagDraft,
    tagOutcome,
    addTagsToSelected,
    canTag: Boolean(updateAssetTags) && selectedAssetList.length > 0,
    availableTags,
    moveOutcome,
    dismissMoveOutcome: () => {
      moveOutcomeEpochRef.current += 1;
      setMoveOutcome(null);
    },
    discardSelected,
    discardPrompt,
    resolveDiscardPrompt,
    cancelDiscard,
    moveSelectedToCharacter,
    moveOpen,
    setMoveOpen,
    moveCharacterId,
    setMoveCharacterId,
    editModels,
    detailModels,
    availableUpscaleEngines,
    depthAvailability,
    depthAvailabilityForModel,
    defaultDepthModel: defaultDepthModelFor(models),
    // The Iris restoration preview plans the selection against its project (sc-25683).
    projectId: activeProject?.id ?? null,
    token,
  };
}

// The selection toolbar: appears once anything is selected. `showDiscard` lets a host hide
// the trash action where it doesn't apply (e.g. a Trashcan view, where items are already
// discarded). `allowLibraryTarget` adds "Assets Library" as a Move destination (sc-8341) —
// used on the Character Assets page to promote media back into the Main Library.
export function AssetSelectionBar({ batch, showDiscard = true, allowLibraryTarget = false }) {
  const {
    selectedAssetIds,
    eligibleSelected,
    movableSelected,
    availableCharacters,
    availableDatasets = [],
    datasetEligibleSelected = [],
    setBatchOpen,
    bulkAction,
    moveOutcome,
    dismissMoveOutcome,
    discardSelected,
    discardPrompt,
    resolveDiscardPrompt,
    cancelDiscard,
    moveOpen,
    setMoveOpen,
    moveCharacterId,
    setMoveCharacterId,
    moveSelectedToCharacter,
    clearSelection,
    tagOpen,
    setTagOpen,
    tagDraft,
    setTagDraft,
    tagOutcome,
    addTagsToSelected,
    canTag,
    availableTags = [],
  } = batch;
  const tagSuggestionsId = React.useId();

  // Rendered independently of the toolbar's own visibility gate: the confirmation snapshots
  // its targets, so it must survive even if the selection state momentarily empties.
  const discardDialog = discardPrompt ? (
    <DiscardUpscaledDialog
      sourceCount={discardPrompt.sources.length}
      busy={bulkAction === "discard"}
      onDiscardBoth={() => resolveDiscardPrompt(true)}
      onDiscardUpscaledOnly={() => resolveDiscardPrompt(false)}
      onCancel={cancelDiscard}
    />
  ) : null;

  const moveOutcomeAlert = moveOutcome?.kind === "dataset" ? (
    <div className="batch-move-outcome" role={moveOutcome.failures.length ? "alert" : "status"}>
      <span>
        {moveOutcome.failures.length
          ? `Could not add ${moveOutcome.failures.length} image${moveOutcome.failures.length === 1 ? "" : "s"} to “${moveOutcome.datasetName}”. They remain selected. ${moveOutcome.failures[0].message}`
          : `Added ${moveOutcome.succeeded} image${moveOutcome.succeeded === 1 ? "" : "s"} to “${moveOutcome.datasetName}”.${
              moveOutcome.skipped ? ` ${moveOutcome.skipped} already in the dataset.` : ""
            }`}
      </span>
      <button aria-label="Dismiss move result" onClick={dismissMoveOutcome} type="button">
        Dismiss
      </button>
    </div>
  ) : moveOutcome ? (
    <div className="batch-move-outcome" role="alert">
      <span>
        Moved {moveOutcome.succeeded}; {moveOutcome.failures.length} failed. Failed assets remain selected.
        {moveOutcome.failures[0]?.message ? ` ${moveOutcome.failures[0].message}` : ""}
      </span>
      <button aria-label="Dismiss move result" onClick={dismissMoveOutcome} type="button">
        Dismiss
      </button>
    </div>
  ) : null;

  const tagOutcomeNotice = tagOutcome ? (
    <div className="batch-tag-outcome" role={tagOutcome.failures.length ? "alert" : "status"}>
      Tags added to {tagOutcome.succeeded} asset{tagOutcome.succeeded === 1 ? "" : "s"}.
      {tagOutcome.failures.length ? ` ${tagOutcome.failures.length} failed. ${tagOutcome.failures[0].message} Retry to finish adding these tags.` : ""}
    </div>
  ) : null;

  if (selectedAssetIds.size === 0) {
    return (
      <>
        {moveOutcomeAlert}
        {tagOutcomeNotice}
        {discardDialog}
      </>
    );
  }

  // Move destinations: the Main Library (optional), every non-archived character, then every
  // image training dataset (a copy — see addSelectedToDataset).
  const libraryTargets = allowLibraryTarget ? [{ id: LIBRARY_MOVE_TARGET, name: "Assets Library" }] : [];
  const datasetTargets = availableDatasets.map((dataset) => ({ id: datasetMoveTarget(dataset.id), name: dataset.name }));
  const moveTargets = [...libraryTargets, ...availableCharacters, ...datasetTargets];
  const toLibrary = moveCharacterId === LIBRARY_MOVE_TARGET;
  const toDataset = Boolean(datasetIdFromMoveTarget(moveCharacterId));
  const moveCount = toDataset ? datasetEligibleSelected.length : movableSelected.length;
  const canOpenMove = movableSelected.length > 0 || (datasetTargets.length > 0 && datasetEligibleSelected.length > 0);
  const targetOption = (target) => (
    <option key={target.id} value={target.id}>
      {target.name}
    </option>
  );

  return (
    <div className="batch-selection-bar">
      <span>
        {selectedAssetIds.size} selected
        {eligibleSelected.length !== selectedAssetIds.size
          ? ` · ${eligibleSelected.length} image${eligibleSelected.length === 1 ? "" : "s"}`
          : ""}
      </span>
      <button className="primary" disabled={!eligibleSelected.length || Boolean(bulkAction)} onClick={() => setBatchOpen(true)} type="button">
        Batch…
      </button>
      <button aria-expanded={Boolean(tagOpen)} disabled={!canTag || Boolean(bulkAction)} onClick={() => setTagOpen((open) => !open)} type="button">
        Add tags
      </button>
      {showDiscard ? (
        <button className="danger-action" disabled={Boolean(bulkAction)} onClick={discardSelected} type="button">
          {bulkAction === "discard" ? "Discarding…" : "Discard"}
        </button>
      ) : null}
      {moveTargets.length ? (
        <button
          disabled={!canOpenMove || Boolean(bulkAction)}
          onClick={() =>
            setMoveOpen((open) => {
              const next = !open;
              if (next && !moveTargets.some((target) => target.id === moveCharacterId)) {
                setMoveCharacterId(moveTargets[0]?.id ?? "");
              }
              return next;
            })
          }
          title={canOpenMove ? undefined : "No movable media selected"}
          type="button"
        >
          Move
        </button>
      ) : null}
      <button onClick={clearSelection} type="button">
        Clear
      </button>
      {moveOutcomeAlert}
      {tagOutcomeNotice}
      {tagOpen ? (
        <form className="batch-tag-picker" onSubmit={(event) => { event.preventDefault(); addTagsToSelected(); }}>
          <label htmlFor={`${tagSuggestionsId}-input`}>Tags to add</label>
          <input
            autoFocus
            disabled={Boolean(bulkAction)}
            id={`${tagSuggestionsId}-input`}
            list={tagSuggestionsId}
            onChange={(event) => setTagDraft(event.target.value)}
            placeholder="portrait, outdoors…"
            value={tagDraft}
          />
          <datalist id={tagSuggestionsId}>
            {availableTags.map((tag) => <option key={tag} value={tag} />)}
          </datalist>
          <button className="primary" disabled={!canTag || Boolean(bulkAction) || !parseAssetTags(tagDraft).length} type="submit">
            {bulkAction === "tag" ? "Adding tags…" : "Apply tags"}
          </button>
          <button disabled={Boolean(bulkAction)} onClick={() => setTagOpen(false)} type="button">Cancel</button>
          <small>Separate tags with commas. Existing tags are kept.</small>
        </form>
      ) : null}
      {moveOpen && moveTargets.length ? (
        <div className="batch-move-picker">
          <select
            aria-label="Move target"
            onChange={(event) => setMoveCharacterId(event.target.value)}
            value={moveCharacterId}
          >
            {datasetTargets.length ? (
              <>
                {libraryTargets.map(targetOption)}
                {availableCharacters.length ? <optgroup label="Characters">{availableCharacters.map(targetOption)}</optgroup> : null}
                <optgroup label="Datasets">{datasetTargets.map(targetOption)}</optgroup>
              </>
            ) : (
              moveTargets.map(targetOption)
            )}
          </select>
          <button
            className="primary"
            disabled={!moveCharacterId || !moveCount || Boolean(bulkAction)}
            onClick={moveSelectedToCharacter}
            type="button"
          >
            {bulkAction === "move"
              ? toDataset ? "Adding…" : "Moving…"
              : toDataset
                ? `Add ${moveCount} image${moveCount === 1 ? "" : "s"} to dataset`
                : `Move ${moveCount} to ${toLibrary ? "library" : "assets"}`}
          </button>
          <button onClick={() => setMoveOpen(false)} type="button">
            Cancel
          </button>
          {toDataset ? (
            <small>
              Copies the images into the dataset; they stay in your library.
              {datasetEligibleSelected.length !== selectedAssetIds.size ? " Only images can be added." : ""}
            </small>
          ) : null}
        </div>
      ) : null}
      {discardDialog}
    </div>
  );
}

// Confirmation shown when a bulk Discard selection contains folded upscales: an upscaled
// tile hides its source original, so this asks whether to trash those originals too. Escape
// or a backdrop click (via the shared Modal) cancels and discards nothing. The three explicit
// outcomes — both / upscaled-only / cancel — avoid the OK/Cancel ambiguity of window.confirm
// (here "cancel" still leaves the upscaled undeleted, which OK/Cancel could not convey).
function DiscardUpscaledDialog({ sourceCount, busy, onDiscardBoth, onDiscardUpscaledOnly, onCancel }) {
  const plural = sourceCount === 1 ? "" : "s";
  return (
    <Modal className="discard-confirm-modal" help={false} labelledBy="discard-confirm-title" onClose={onCancel}>
      <h2 className="discard-confirm-title" id="discard-confirm-title">
        Discard source image{plural} too?
      </h2>
      <p className="discard-confirm-body">
        Your selection includes upscaled image{plural} with{" "}
        {sourceCount === 1 ? "a source original" : `${sourceCount} source originals`} still in your library.
        Discard the source original{plural} as well, or only the upscaled image{plural}?
      </p>
      <div className="discard-confirm-actions">
        <button disabled={busy} onClick={onCancel} type="button">
          Cancel
        </button>
        <button disabled={busy} onClick={onDiscardUpscaledOnly} type="button">
          Only the upscaled
        </button>
        <button className="danger-action" disabled={busy} onClick={onDiscardBoth} type="button">
          Discard both
        </button>
      </div>
    </Modal>
  );
}

// The batch-operations modal (upscale / detail / edit). Renders only while open.
export function AssetBatchModal({ batch }) {
  if (!batch.batchOpen) return null;
  return (
    <BatchOperationsPanel
      assets={batch.eligibleSelected}
      editModels={batch.editModels}
      detailModels={batch.detailModels}
      upscaleEngines={batch.availableUpscaleEngines}
      depthAvailability={batch.depthAvailability}
      depthAvailabilityFor={batch.depthAvailabilityForModel}
      defaultDepthModel={batch.defaultDepthModel}
      initialOp={batch.batchInitialOp ?? undefined}
      projectId={batch.projectId}
      token={batch.token}
      busy={Boolean(batch.batch?.submitting)}
      items={batch.batchItems}
      progress={batch.batchProgress}
      onRun={batch.runBatch}
      onClose={batch.closeBatch}
    />
  );
}
