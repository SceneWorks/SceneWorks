import { useMediaTicket } from "../../hooks/useMediaTicket.js";
import React from "react";
import { itemSplit } from "../../training/irisCurricula.js";

import { AssetThumbnail } from "../../components/assetMedia.jsx";
import { videoDatasetExportUrl } from "../../api/catalogsMedia.js";
import { CompactSelector } from "../../components/CompactSelector.jsx";
import { DatasetAddDialog } from "../../components/DatasetAddDialog.jsx";
import { DatasetCaptionDialog } from "../../components/DatasetCaptionDialog.jsx";
import { DatasetParquetImportDialog } from "../../components/DatasetParquetImportDialog.jsx";
import { DatasetPromptBatchDialog } from "../../components/DatasetPromptBatchDialog.jsx";
import { errorMessage } from "../../errorMessage.js";
import { Icon } from "../../components/Icons.jsx";
import { OverflowMenu } from "../../components/OverflowMenu.jsx";
import { WorkPanel } from "../../components/WorkPanel.jsx";
import { ValidationSummary } from "../../validation/Validation.jsx";
import { DatasetTrainingExtras } from "./DatasetTrainingExtras.jsx";
import { HelpLink } from "../../help/HelpLink.jsx";
import { useHelpSubView, useRestoredSubView } from "../../help/useHelpSubView.js";
import { dataSetsHelp } from "./dataSets.help.js";
import {
  DatasetDoctorDistributions,
  DatasetDoctorReadout,
  DatasetDoctorSummary,
  NearDuplicateClusters,
} from "./DatasetDoctor.jsx";
import { DatasetMoveDialog, DatasetRenameFilesDialog } from "./DatasetPanelDialogs.jsx";
import { DatasetCaptionCard } from "./DatasetCaptionCard.jsx";
import { DatasetCaptionWindow } from "./DatasetCaptionWindow.jsx";
import { useLatestHandlers } from "../../training/useLatestHandlers.js";
import { useDatasetPreviewController, usePublishDatasetPreview } from "../../training/datasetPreviewController.js";
import {
  datasetItemCount, datasetItemSelectionKey, assetDisplayName, duplicateFilenameAssetIds,
} from "../../training/datasetHelpers.js";
import { captionAlignmentFlaggedItemIds } from "../../training/datasetReadiness.js";
import { joyCaptionExtraOptions, joyCaptionLengths, joyCaptionTypes } from "../../training/joyCaptionPrompts.js";
import {
  subjectMaskStatusByItemId,
  subjectMaskUrl,
} from "../../training/subjectMasks.js";

// SW-7468: the results zone's tabs, in order: the image grid, then Training extras.
const RESULTS_TABS = ["grid", "extras"];

// Character kinds arrive lowercase ("person" / "style" / "object"); the chip shows them capitalized.
function characterKindLabel(type) {
  return type ? type.charAt(0).toUpperCase() + type.slice(1) : "";
}

// A member has an unresolved finding when the readiness report flags it at warn/fatal
// and the user hasn't dismissed that flag. Same predicate the per-thumbnail badge reads,
// so the "Flagged" filter and the badges never disagree.
function hasActiveFlags(entry) {
  return (entry?.flags ?? []).some(
    (flag) => !flag.acknowledged && (flag.severity === "warn" || flag.severity === "fatal"),
  );
}

// Health tiles (SW-7467): each tile is a grid filter showing how many cards it leaves, so the
// count on a tile always matches the cards shown when it is pressed. The readiness dot + sentence
// that closed the old health rail trails the tiles.
function DatasetHealthTiles({ tiles, active, onSelect, valid, video }) {
  return (
    <div className="dataset-health-tiles">
      <div className="dataset-health-tile-row" role="group" aria-label={video ? "Filter clips" : "Filter images"}>
        {tiles.map((tile) => (
          <button
            aria-pressed={active === tile.id}
            className={[
              "dataset-health-tile",
              active === tile.id ? "active" : "",
              tile.attention && tile.count ? "needs-attention" : "",
            ].filter(Boolean).join(" ")}
            key={tile.id}
            onClick={() => onSelect(tile.id)}
            type="button"
          >
            <span className="dataset-health-tile-count">{tile.count}</span>{" "}
            <span className="dataset-health-tile-label">{tile.label}</span>
          </button>
        ))}
      </div>
      <span className="dataset-health-status">
        <span className={valid ? "training-valid-dot valid" : "training-valid-dot"} aria-hidden="true" />
        {valid ? "Ready for downstream steps"
          : video ? "Keep clips in Dataset Catalogs to build a video dataset" : "Add image assets to build this dataset"}
      </span>
    </div>
  );
}

// Dataset-editor panel (sc-4199): extracted verbatim from TrainingStudio so the
// dataset name/prefix fields, health summary, caption grid, and the add/caption
// dialogs live in their own component. All state and handlers are owned by the
// TrainingStudio screen and passed in as props.
//
// sc-10481 re-cuts it onto the page-frame standard: one WorkPanel is the Purpose
// zone, and the caption grid becomes a bare Results zone beneath it.
//
// SW-7467 regroups the Purpose zone: a breadcrumb row carrying the dataset switcher (the
// app topbar is a shared title + blurb with no per-page slot, and this panel owns the
// switcher's state, so the breadcrumb lives at the top of the panel); one identity row
// (thumb, name, character chip, meta line | save state, Save, ⋯ Dataset options); a
// hairline; a toolbar of four entry points (Add images ▾, Caption ▾, Subject masks,
// Tools ▾); health tiles that double as the grid filters; and the Dataset Doctor
// collapsed to one summary line that expands to the full readout.
//
// SW-7468 splits the results zone into two tabs: the image grid (simplified cards) and Training
// extras, the per-item table that took over the cards' Holdout / subject-mask / LTX controls and the
// old Iris sidecars disclosure.
export function DatasetEditorPanel({
  datasetSession,
  captionSession,
  doctorSession,
  config,
  maskSession = {},
  // Instruction-edit pairs (sc-24161): per-item ordered reference rails. Absent (or a 0 cap — no
  // trainable edit target) leaves the editor exactly as it was.
  editPairSession = {},
}) {
  useMediaTicket();
  const {
    loadingDatasets, onRefreshDatasets, busyDatasetId, datasetThumbAsset, datasets,
    startNewDataset, openDataset, activeDataset, selectedDatasetId, datasetsError,
    datasetError, datasetMessage, draftName, setDraftName, dirty, discardDraft,
    setAddDialogOpen, renamePrefix, setRenamePrefix, renaming, memberAssets,
    applyOrderedNames, setCaptionDialog, health, canSave, saveValidity, saveDataset,
    savingDataset, unavailableAssetIds, removeUnavailableAsset,
    onImportParquet, onDeleteDataset, deletingDataset,
    onMoveDataset, movingDataset = false, destinationWorkspaces = [], savedDraft,
  } = datasetSession;
  const {
    captionDraftById, namedCaptionsById = {}, holdoutById = {}, onToggleHoldout, onPreview, updateCaption, captioning, addDialogOpen,
    selectedAssetIds, addAssets, handleImport, captionDialog, updateCaptionSetting,
    runCaptionJob, toggleCaptionExtraOption, displayedCaptionPrompt, captionSettings,
    captionModelMissing = false, onDownloadCaptionModel, captionModelSizeLabel = "",
    captionModelName = "JoyCaption", loopCaptionModel, onDownloadLoopModel,
  } = captionSession;
  const { datasetDoctor, readinessByKey, onToggleItemAck } = doctorSession;
  const {
    imageAssets, characters, associatedCharacterId, setActiveView, importingAssets, importProgress, onCancelImport,
    gpuOptions, onUploadPreparedBundle, onRemovePreparedBundle, onIrisSidecar,
  } = config;
  const {
    referenceCap = 0, referenceDraftById = {}, setItemReferences, addItemReferences,
    importItemReferences, editPairsMode = false, setEditPairsMode,
  } = editPairSession;
  // Only the CURRENT members count: drafts for removed items linger in the map (the save payload
  // ignores them) and must not lock the toggle on.
  const hasEditPairs = (memberAssets ?? []).some((asset) => referenceDraftById[asset.id]?.length);
  // The rails show once the user turns edit pairs on, or whenever the dataset already has some.
  const showEditPairs = referenceCap > 0 && (editPairsMode || hasEditPairs);
  const [referencePickerFor, setReferencePickerFor] = React.useState(null);
  // The header/toolbar dialogs, each keyed to the dataset it was opened for so switching or
  // clearing the dataset (a finished move) closes it.
  const [moveDialogFor, setMoveDialogFor] = React.useState(null);
  const [renameFilesDialogFor, setRenameFilesDialogFor] = React.useState(null);
  const [addDialogTab, setAddDialogTab] = React.useState("file");
  const [doctorExpandedFor, setDoctorExpandedFor] = React.useState(null);
  const assetsById = React.useMemo(
    () => new Map((imageAssets ?? []).map((asset) => [asset.id, asset])),
    [imageAssets],
  );
  // Local aliases for the doctor readout's report/loading, still referenced directly by
  // the distributions block and the per-card readiness badges below.
  const { report: readiness = null, loading: readinessLoading = false } = datasetDoctor ?? {};
  // The pencil button next to a saved dataset's name is a rename affordance: it focuses
  // the (otherwise chrome-less) name input rather than opening anything.
  const nameInputRef = React.useRef(null);
  const [captionFocus, setCaptionFocus] = React.useState(null);
  const focusedCaptionId = captionFocus?.datasetId === activeDataset?.id ? captionFocus?.assetId : null;
  // Back from Help returns to this filter and results tab (E4).
  const restoredFilter = useRestoredSubView(dataSetsHelp, "filter");
  const restoredResultsTab = useRestoredSubView(dataSetsHelp, "tab");
  const [captionFilter, setCaptionFilter] = React.useState(restoredFilter ?? "all");
  const [parquetDialogOpen, setParquetDialogOpen] = React.useState(false);
  const [promptBatchDialogOpen, setPromptBatchDialogOpen] = React.useState(false);
  const [parquetImporting, setParquetImporting] = React.useState(false);
  const [parquetError, setParquetError] = React.useState("");
  // SW-7468: the results zone shows either the image grid or the Training extras table. The table
  // mounts on its first visit and then stays mounted (hidden) for that dataset, so a bulk attach keeps
  // running and the turned-on columns stay on while the user looks at the grid.
  const [resultsTab, setResultsTab] = React.useState(restoredResultsTab ?? "grid");
  const [extrasVisitedFor, setExtrasVisitedFor] = React.useState(null);
  const resultsTabRefs = React.useRef({});
  // Subject masks (sc-2126): the overlay toggle. Replacement uploads live in the Training extras tab.
  const { projectId: maskProjectId, report: maskReport, onGenerateMasks, onUploadMask, onRemoveMask } = maskSession;
  const [showMaskOverlay, setShowMaskOverlay] = React.useState(false);
  // A replacement mask uploaded in Training extras turns the grid's overlay on, as the card's did.
  const revealMasks = React.useCallback(() => setShowMaskOverlay(true), []);
  // Only trust a report for the dataset on screen — item ids repeat across datasets.
  const activeMaskReport = maskReport && maskReport.datasetId === activeDataset?.id ? maskReport : null;
  const maskStatusByItemId = React.useMemo(() => subjectMaskStatusByItemId(activeMaskReport), [activeMaskReport]);
  const video = activeDataset?.modality === "video";
  const parquetImportDisabled = !draftName.trim() || memberAssets.length > 0 || parquetImporting;

  async function runParquetImport(settings) {
    if (typeof onImportParquet !== "function" || parquetImporting) return;
    setParquetImporting(true);
    setParquetError("");
    try {
      await onImportParquet(settings);
      setParquetDialogOpen(false);
    } catch (error) {
      setParquetError(errorMessage(error, "Could not start the Parquet import."));
    } finally {
      setParquetImporting(false);
    }
  }
  // sc-8564: resolve a near-dup cluster's item ids (server dataset-item ids — the readiness report's
  // `itemId` / flag `peers`) back to member assets, so the cluster view can render each sibling's
  // thumbnail. Use the editor's selection key for both library and dataset-owned images.
  const assetByItemId = React.useMemo(() => {
    const byAssetId = new Map((memberAssets ?? []).map((asset) => [asset.id, asset]));
    const map = new Map();
    for (const [index, item] of (activeDataset?.items ?? []).entries()) {
      const asset = byAssetId.get(datasetItemSelectionKey(activeDataset, item, index));
      if (asset) {
        map.set(item.id, asset);
      }
    }
    return map;
  }, [activeDataset, memberAssets]);
  const renderClusterThumbnail = (itemId) => {
    const asset = assetByItemId.get(itemId);
    return asset ? (
      <AssetThumbnail asset={asset} />
    ) : (
      <span className="dataset-doctor-nearup-thumb-missing" role="img" aria-label="Image unavailable">Unavailable</span>
    );
  };

  // sc-2022: the dataset's owning character, shown as a chip beside the name so the set's
  // subject (and the readiness kind it drives) is visible without opening Characters.
  const associatedCharacter = associatedCharacterId
    ? (characters ?? []).find((character) => character.id === associatedCharacterId)
    : null;

  const savedItemBySelection = React.useMemo(
    () => new Map((activeDataset?.items ?? []).map((item, index) => [datasetItemSelectionKey(activeDataset, item, index), item])),
    [activeDataset],
  );
  // Holdout is an Iris generation split, so its tile (like the Training extras column) exists only
  // while an Iris generation target is usable; Flagged reads the Doctor, which only assesses image
  // datasets.
  const canToggleHoldout = !video && typeof onToggleHoldout === "function";
  const duplicateNameIds = React.useMemo(() => duplicateFilenameAssetIds(memberAssets), [memberAssets]);
  // One predicate per tile: the tile's count and the grid it filters both come from it.
  const filterPredicates = React.useMemo(() => ({
    missing: (asset) => !String(captionDraftById[asset.id]?.text ?? "").trim(),
    flagged: (asset) => hasActiveFlags(readinessByKey?.get(asset.id)),
    duplicates: (asset) => duplicateNameIds.has(asset.id),
    holdout: (asset) => itemSplit(holdoutById, asset.id, savedItemBySelection.get(asset.id)) === "holdout",
  }), [captionDraftById, readinessByKey, duplicateNameIds, holdoutById, savedItemBySelection]);
  const healthTiles = React.useMemo(() => {
    const count = (id) => memberAssets.filter(filterPredicates[id]).length;
    return [
      { id: "all", label: "All", count: memberAssets.length },
      { id: "missing", label: "Missing caption", count: count("missing"), attention: true },
      !video && { id: "flagged", label: "Flagged", count: count("flagged"), attention: true },
      { id: "duplicates", label: "Duplicate names", count: count("duplicates"), attention: true },
      canToggleHoldout && { id: "holdout", label: "Holdout", count: count("holdout") },
    ].filter(Boolean);
  }, [memberAssets, filterPredicates, video, canToggleHoldout]);
  // Header count reads the Missing tile (always second) itself, so the two always agree.
  const captionedCount = memberAssets.length - healthTiles[1].count;
  // A tile that went away (Flagged on a clip set, Holdout once no Iris target is usable) falls back to All.
  const visibleFilter = healthTiles.some((tile) => tile.id === captionFilter) ? captionFilter : "all";
  const visibleAssets = React.useMemo(() => visibleFilter === "all" ? memberAssets : memberAssets.filter((asset) => {
    // Keep the active editor mounted until focus leaves, even when its first
    // keystroke resolves the Missing filter. Draft state remains owner-scoped.
    if (asset.id === focusedCaptionId) return true;
    return filterPredicates[visibleFilter](asset);
  }), [memberAssets, focusedCaptionId, visibleFilter, filterPredicates]);
  // Only derivable once the report exists — an item with no entry is "not assessed yet",
  // never silently ready (sc-6534). That includes an image added since the report, which has no entry
  // until the dataset is saved and checked again.
  const readyCount = React.useMemo(
    () => readiness ? memberAssets.filter((asset) => {
      const entry = readinessByKey?.get(asset.id);
      return Boolean(entry) && !hasActiveFlags(entry);
    }).length : 0,
    [readiness, memberAssets, readinessByKey],
  );
  // Re-caption mismatched images… targets the same caption-mismatch findings as the Doctor readout's own
  // Re-caption button.
  const recaptionFlaggedIds = React.useMemo(() => captionAlignmentFlaggedItemIds(readiness), [readiness]);
  const doctorKey = activeDataset?.id ?? "draft";
  const doctorExpanded = doctorExpandedFor === doctorKey;
  // The results tabs follow the WAI-ARIA tabs pattern, like the Character Studio tablist: one tab
  // in the Tab order, arrows wrap, Home/End jump to the ends, and selection follows focus. A tab
  // names its panel only while that panel is mounted.
  const resultsPanelMounted = { grid: resultsTab === "grid", extras: resultsTab === "extras" || extrasVisitedFor === doctorKey };
  // The help icon follows the open dialog (and the Add images tab), the expanded Doctor readout,
  // the health-tile filter and the results tab, most specific first (dataSets.help.js).
  const [addTab, setAddTab] = React.useState(null);
  const moveDialogOpen = Boolean(moveDialogFor && moveDialogFor === activeDataset?.id && onMoveDataset);
  const renameFilesDialogOpen = Boolean(renameFilesDialogFor && renameFilesDialogFor === activeDataset?.id);
  const promptBatchOpen = Boolean(promptBatchDialogOpen && activeDataset?.id);
  const openDialog = addDialogOpen ? "add"
    : referencePickerFor ? "references"
      : captionDialog ? "caption"
        : promptBatchOpen ? "prompt-batch"
          : parquetDialogOpen ? "parquet"
            : moveDialogOpen ? "move"
              : renameFilesDialogOpen ? "rename-files" : null;
  useHelpSubView(dataSetsHelp, {
    add: addDialogOpen ? addTab : null,
    dialog: openDialog,
    doctor: doctorExpanded ? "findings" : null,
    filter: resultsTab === "grid" && visibleFilter !== "all" ? visibleFilter : null,
    tab: resultsTab,
  });
  function selectResultsTab(id) {
    setResultsTab(id);
    if (id === "extras") setExtrasVisitedFor(doctorKey);
  }
  function onResultsTabKeyDown(event) {
    const index = RESULTS_TABS.indexOf(resultsTab);
    const next = {
      ArrowRight: (index + 1) % RESULTS_TABS.length,
      ArrowLeft: (index - 1 + RESULTS_TABS.length) % RESULTS_TABS.length,
      Home: 0,
      End: RESULTS_TABS.length - 1,
    }[event.key];
    if (next === undefined) return;
    event.preventDefault();
    selectResultsTab(RESULTS_TABS[next]);
    resultsTabRefs.current[RESULTS_TABS[next]]?.focus();
  }

  // SW-7466: the large viewer opens in dataset mode, bound to this dataset's live drafts and actions.
  const previewController = useDatasetPreviewController(activeDataset, savedDraft);
  const cardHandlers = useLatestHandlers({
    preview: (asset) => onPreview(asset, visibleAssets, previewController.open(visibleAssets)),
    toggleItemAck: onToggleItemAck,
    pickReferences: setReferencePickerFor,
    setItemReferences,
    updateCaption,
    toggleHoldout: onToggleHoldout,
    removeAsset: removeUnavailableAsset,
    recaption: (asset) => setCaptionDialog({ type: "item", member: asset }),
  });
  const previewState = React.useMemo(() => ({
    datasetName: draftName.trim() || activeDataset?.name || "Untitled dataset",
    filterLabel: healthTiles.find((tile) => tile.id === visibleFilter)?.label ?? "All",
    video,
    memberById: new Map(memberAssets.map((asset) => [asset.id, asset])),
    captionDraftById,
    readinessByKey,
    holdoutById,
    savedItemBySelection,
    canToggleHoldout,
    canToggleItemAck: typeof onToggleItemAck === "function",
    captioning,
    handlers: cardHandlers,
  }), [draftName, activeDataset?.name, healthTiles, visibleFilter, video, memberAssets, captionDraftById, readinessByKey,
    holdoutById, savedItemBySelection, canToggleHoldout, onToggleItemAck, captioning, cardHandlers]);
  usePublishDatasetPreview(previewController, previewState);

  // Save state (sc-11970): unsaved changes pair the "Unsaved changes" pill with a Discard
  // action that reverts the draft to the last saved state. A saved, clean dataset reads
  // "Saved" (its version sits in the meta line); an unstarted draft shows "Draft".
  const statusPill = dirty ? (
    <span className="dataset-status-row">
      <span className="dataset-status-pill unsaved">
        <span className="dataset-status-dot" aria-hidden="true" />
        Unsaved changes
      </span>
      {typeof discardDraft === "function" ? (
        <button
          className="secondary-action"
          onClick={discardDraft}
          type="button"
        >
          Discard
        </button>
      ) : null}
    </span>
  ) : activeDataset ? (
    <span className="dataset-status-pill saved">Saved</span>
  ) : (
    <span className="dataset-status-pill">Draft</span>
  );
  const unit = video ? "clip" : "image";
  const thumbAsset = (activeDataset ? datasetThumbAsset?.(activeDataset) : null) ?? memberAssets[0] ?? null;
  const openAddDialog = (tab) => {
    setAddDialogTab(tab);
    setAddDialogOpen(true);
  };
  const moveBlocked = dirty || movingDataset || savingDataset || deletingDataset;
  const renameFilesDisabled = !activeDataset?.id || renaming || !memberAssets.length;

  // ⋯ Dataset options: the dataset-level actions that used to sit beside the switcher.
  const datasetOptions = [
    { id: "rename", label: "Rename", onSelect: () => nameInputRef.current?.focus() },
    activeDataset && onMoveDataset && {
      id: "move",
      label: "Move to workspace…",
      disabled: moveBlocked,
      title: dirty ? "Save or discard changes before moving" : "Move this dataset to another workspace",
      onSelect: () => setMoveDialogFor(activeDataset.id),
    },
    {
      id: "refresh",
      label: loadingDatasets ? "Refreshing…" : "Refresh from disk",
      disabled: loadingDatasets,
      onSelect: onRefreshDatasets,
    },
    activeDataset && {
      id: "delete",
      label: deletingDataset ? "Deleting…" : "Delete dataset…",
      danger: true,
      disabled: deletingDataset || movingDataset,
      title: video ? "Permanently delete this dataset and all its clips and captions" : "Permanently delete this dataset and all its images and captions",
      onSelect: onDeleteDataset,
    },
  ];
  const addImagesItems = [
    { id: "library", label: "From the library…", onSelect: () => openAddDialog("library") },
    { id: "files", label: "From files (images + .txt/.json captions)…", onSelect: () => openAddDialog("file") },
    {
      id: "parquet",
      label: "Import Parquet shards…",
      disabled: parquetImportDisabled,
      title: !draftName.trim()
        ? "Name the dataset before importing"
        : memberAssets.length
          ? "Parquet import currently requires an empty dataset"
          : activeDataset?.id
            ? "Import URL/caption rows from local Parquet shards"
            : "Create this empty dataset and import URL/caption rows",
      onSelect: () => {
        setParquetError("");
        setParquetDialogOpen(true);
      },
    },
  ];
  const captionItems = [
    { id: "all", label: "Caption all images…", disabled: !memberAssets.length, onSelect: () => setCaptionDialog({ type: "all" }) },
    {
      id: "flagged",
      label: "Re-caption mismatched images…",
      disabled: !recaptionFlaggedIds.length,
      title: recaptionFlaggedIds.length
        ? "Re-caption the images whose caption doesn't match the picture"
        : "No images have a caption that doesn't match the picture",
      onSelect: () => setCaptionDialog({ type: "flagged", itemIds: recaptionFlaggedIds }),
    },
  ];
  const toolItems = video ? [
    { id: "download", label: "Download MP4 and TXT", href: videoDatasetExportUrl(activeDataset.projectId, activeDataset.id), download: true },
  ] : [
    {
      id: "prompt-batch",
      label: "Create prompt batch from dataset…",
      disabled: !activeDataset?.id || !memberAssets.length,
      title: activeDataset?.id ? "Describe each image with a vision model and save the results as an Image Studio prompt batch" : "Save the dataset first",
      onSelect: () => setPromptBatchDialogOpen(true),
    },
    {
      id: "rename-files",
      label: renaming ? "Renaming…" : "Rename files in order…",
      disabled: renameFilesDisabled,
      onSelect: () => setRenameFilesDialogFor(activeDataset.id),
    },
    referenceCap > 0 && {
      id: "edit-pairs",
      label: "Edit pairs",
      checked: showEditPairs,
      disabled: hasEditPairs,
      onSelect: () => setEditPairsMode?.(!editPairsMode),
    },
  ];

  return (
    <fieldset disabled={movingDataset} style={{ display: "contents" }}>
      {datasetsError ? <p className="inline-warning">{datasetsError}</p> : null}
      {datasetError ? <p className="inline-warning">{datasetError}</p> : null}
      {datasetMessage ? <p className="inline-success">{datasetMessage}</p> : null}

      <WorkPanel className="dataset-work-panel">
        <nav aria-label="Breadcrumb" className="dataset-breadcrumb">
          <span className="dataset-breadcrumb-root">Data sets</span>
          <span aria-hidden="true" className="dataset-breadcrumb-sep">/</span>
          <CompactSelector
            busyId={busyDatasetId}
            createLabel="New dataset"
            getSubtitle={(dataset) => {
              const count = datasetItemCount(dataset);
              return `${count} item${count === 1 ? "" : "s"}`;
            }}
            getThumbAsset={datasetThumbAsset}
            items={datasets}
            label="Select dataset"
            onCreate={startNewDataset}
            onSelect={(dataset) => openDataset(dataset.id)}
            placeholder={activeDataset ? activeDataset.name : "New dataset"}
            selectedId={selectedDatasetId}
          />
        </nav>
        <div className="dataset-identity-row">
          <div className="dataset-identity">
            <span className="dataset-identity-thumb" aria-hidden="true">
              {thumbAsset ? <AssetThumbnail asset={thumbAsset} /> : video ? <Icon.Video size={20} /> : <Icon.Image size={20} />}
            </span>
            <div className="dataset-identity-text">
              <div className="dataset-name-row">
                {activeDataset ? (
                  <span className="dataset-name-inline">
                    <input
                      aria-label="Dataset name"
                      className="dataset-name-input"
                      onChange={(event) => setDraftName(event.target.value)}
                      placeholder="Character portrait set"
                      ref={nameInputRef}
                      value={draftName}
                    />
                    <button
                      className="dataset-rename-button"
                      onClick={() => nameInputRef.current?.focus()}
                      title="Rename dataset"
                      type="button"
                    >
                      <Icon.Pencil size={14} />
                    </button>
                  </span>
                ) : (
                  <input
                    aria-label="Dataset name"
                    className="dataset-name-input boxed"
                    onChange={(event) => setDraftName(event.target.value)}
                    placeholder="Name this dataset…"
                    ref={nameInputRef}
                    value={draftName}
                  />
                )}
                {associatedCharacter ? (
                  <span className="dataset-character-chip">
                    {associatedCharacter.type ? `${characterKindLabel(associatedCharacter.type)} · ` : ""}
                    {associatedCharacter.name}
                  </span>
                ) : null}
              </div>
              <p className="dataset-meta">
                {video ? "Video dataset" : "Image dataset"} · <span className="dataset-num">{health.itemCount}</span>{" "}
                {unit}{health.itemCount === 1 ? "" : "s"}
                {activeDataset ? <> · Version <span className="dataset-num">{activeDataset.version}</span></> : null}
                {" · "}Train it in the{" "}
                <button className="link-button" onClick={() => setActiveView?.("Train")} type="button">
                  Training Studio
                </button>
              </p>
            </div>
          </div>
          <div className="dataset-identity-actions">
            {statusPill}
            <button className="primary-action dataset-save" disabled={!canSave} onClick={saveDataset} type="button">
              {savingDataset ? "Saving" : activeDataset ? "Save dataset" : "Create dataset"}
            </button>
            <OverflowMenu
              chevron={false}
              className="dataset-options-button"
              items={datasetOptions}
              label={<Icon.More size={16} />}
              name="Dataset options"
              title="Dataset options"
            />
            {/* The one broken-value case: assets that went rejected/trashed/deleted after
                selection. Missing name / empty selection are requirements — silent, the
                empty field speaks for itself — and the caption/duplicate counts have their
                own home in the health tiles, so this row is usually absent (sc-10648). */}
            <ValidationSummary issues={saveValidity?.surfaced} label="Dataset errors" />
          </div>
        </div>

        <div className="work-panel-divider" />

        <div className="dataset-toolbar" role="group" aria-label="Dataset tools">
          {!video ? (
            <>
              <OverflowMenu
                align="start"
                className="strong"
                items={addImagesItems}
                label={<><Icon.Plus size={14} />Add images</>}
                name="Add images"
              />
              <OverflowMenu
                align="start"
                className="ai-action"
                items={captionItems}
                label={<><Icon.Sparkle size={14} />Caption</>}
                name="Caption"
              />
              {typeof onGenerateMasks === "function" ? (
                <button
                  className="secondary-action ai-action"
                  disabled={!activeDataset?.id || !memberAssets.length || savingDataset}
                  onClick={onGenerateMasks}
                  title="Generate subject masks: segment the person in every image (SAM3) to build per-image subject masks"
                  type="button"
                >
                  <Icon.Wand size={14} />
                  Subject masks
                </button>
              ) : null}
            </>
          ) : null}
          <OverflowMenu
            align="start"
            items={toolItems}
            label={<><Icon.Sliders size={14} />Tools</>}
            name="Tools"
          />
        </div>

        <DatasetHealthTiles
          active={visibleFilter}
          onSelect={setCaptionFilter}
          tiles={healthTiles}
          valid={health.valid}
          video={video}
        />

        {!video && (readiness || readinessLoading) ? (
          <>
            <DatasetDoctorSummary
              controlsId="dataset-doctor-findings"
              expanded={doctorExpanded && Boolean(readiness)}
              itemCount={health.itemCount}
              loading={readinessLoading}
              onToggle={() => setDoctorExpandedFor(doctorExpanded ? null : doctorKey)}
              progress={datasetDoctor?.progress}
              readyCount={readyCount}
              report={readiness}
            />
            {doctorExpanded && readiness ? (
              <div className="dataset-doctor-band" id="dataset-doctor-findings">
                <DatasetDoctorReadout
                  {...datasetDoctor}
                  onRecaptionFlagged={(itemIds) => setCaptionDialog({ type: "flagged", itemIds })}
                />
                <NearDuplicateClusters
                  key={activeDataset?.id ?? "draft"}
                  report={readiness}
                  renderThumbnail={renderClusterThumbnail}
                  itemLabel={(itemId) => assetByItemId.has(itemId) ? assetDisplayName(assetByItemId.get(itemId)) : itemId}
                  onRemoveDuplicates={datasetDoctor?.onRemoveDuplicates}
                  onDeleteSelected={datasetDoctor?.onDeleteSelected}
                  busy={savingDataset || deletingDataset}
                />
                {readiness?.distributions ? (
                  <details className="dataset-doctor-advanced">
                    <summary>Metric distributions (advanced)</summary>
                    <DatasetDoctorDistributions report={readiness} />
                  </details>
                ) : null}
              </div>
            ) : null}
          </>
        ) : null}
      </WorkPanel>

      {loadingDatasets ? <div className="empty-panel compact-panel">Loading training datasets</div> : null}
      {!loadingDatasets && datasets.length === 0 ? (
        <div className="empty-panel compact-panel">
          No training datasets yet — open the dataset selector and pick “New dataset” to start one.{" "}
          <HelpLink topic="data-sets" anchor="choosing-and-naming-a-data-set" />
        </div>
      ) : null}

      {unavailableAssetIds.length ? (
        <div className="training-unavailable-list" aria-label="Unavailable dataset items">
          {unavailableAssetIds.map((assetId) => (
            <div className="training-unavailable-item" key={assetId}>
              <div>
                <strong>{assetId}</strong>
                <span>Asset is no longer available</span>
              </div>
              <button className="secondary-action" onClick={() => removeUnavailableAsset(assetId)} type="button">
                Remove
              </button>
            </div>
          ))}
        </div>
      ) : null}

      <section className="dataset-results">
        <div className="dataset-results-head">
          <div aria-label="Dataset results" className="dataset-results-tabs" role="tablist">
            {[
              ["grid", video ? "Clips & captions" : "Images & captions"],
              ["extras", "Training extras"],
            ].map(([id, label]) => (
              <button
                aria-controls={resultsPanelMounted[id] ? `dataset-results-${id}` : undefined}
                aria-selected={resultsTab === id}
                className={resultsTab === id ? "active" : ""}
                id={`dataset-results-tab-${id}`}
                key={id}
                onClick={() => selectResultsTab(id)}
                onKeyDown={onResultsTabKeyDown}
                ref={(node) => { resultsTabRefs.current[id] = node; }}
                role="tab"
                tabIndex={resultsTab === id ? 0 : -1}
                type="button"
              >
                {label}
              </button>
            ))}
          </div>
          <span className="dataset-count">
            {resultsTab === "grid" && visibleFilter !== "all" ? `${visibleAssets.length} shown · ` : ""}
            {health.itemCount} {video ? "clip" : "image"}{health.itemCount === 1 ? "" : "s"} · {captionedCount} captioned
            {/* Subject masks apply to images only, so a clip set never shows mask coverage. */}
            {activeMaskReport && !video ? (
              <>
                {" · "}
                <span aria-label="Subject mask coverage">
                  {activeMaskReport.masked}/{activeMaskReport.total} masked
                </span>
                {activeMaskReport.empty ? (
                  <span className="dataset-mask-attention"> · {activeMaskReport.empty} with no subject</span>
                ) : null}
              </>
            ) : null}
          </span>
          {resultsTab === "grid" && activeMaskReport?.masked ? (
            <button
              aria-pressed={showMaskOverlay}
              className={["secondary-action", showMaskOverlay ? "active" : ""].filter(Boolean).join(" ")}
              onClick={() => setShowMaskOverlay((shown) => !shown)}
              type="button"
            >
              {showMaskOverlay ? "Hide masks" : "Show masks"}
            </button>
          ) : null}
        </div>

        {resultsTab === "extras" || extrasVisitedFor === doctorKey ? (
          <div
            aria-labelledby="dataset-results-tab-extras"
            hidden={resultsTab !== "extras"}
            id="dataset-results-extras"
            role="tabpanel"
          >
            <DatasetTrainingExtras
              canToggleHoldout={canToggleHoldout}
              holdoutById={holdoutById}
              key={doctorKey}
              maskStatusByItemId={maskStatusByItemId}
              onIrisSidecar={onIrisSidecar}
              onMaskUploaded={revealMasks}
              onRemoveMask={onRemoveMask}
              onRemovePreparedBundle={onRemovePreparedBundle}
              onToggleHoldout={onToggleHoldout}
              onUploadMask={onUploadMask}
              onUploadPreparedBundle={onUploadPreparedBundle}
              rows={memberAssets}
              savedItemBySelection={savedItemBySelection}
              video={video}
            />
          </div>
        ) : null}
        {resultsTab === "grid" ? (
          <div
            aria-labelledby="dataset-results-tab-grid"
            className="training-caption-results"
            id="dataset-results-grid"
            role="tabpanel"
            onFocusCapture={(event) => setCaptionFocus({ datasetId: activeDataset?.id, assetId: event.target.closest("[data-caption-id]")?.dataset.captionId })}
            onBlurCapture={(event) => {
              const nextId = event.relatedTarget?.closest?.("[data-caption-id]")?.dataset.captionId;
              if (!event.currentTarget.contains(event.relatedTarget) || !nextId) setCaptionFocus(null);
            }}
          >
            {!memberAssets.length ? (
              <div className="empty-panel compact-panel">
                {video ? "No clips in this dataset." : "No images yet — use “Add images” to add them from the library or files, or import Parquet shards."}{" "}
                {video ? <HelpLink topic="data-sets" anchor="images--captions" /> : <HelpLink topic="data-sets" anchor="add-images" />}
              </div>
            ) : !visibleAssets.length ? (
              <div className="empty-panel compact-panel">
                {{
                  missing: `Every ${unit} has a caption.`,
                  flagged: "No images carry an unresolved quality finding.",
                  duplicates: `No two ${unit}s share a filename.`,
                  holdout: `No ${unit}s are held out.`,
                }[visibleFilter]}{" "}
                <HelpLink topic="data-sets" anchor="caption-filters" />
              </div>
            ) : (
              <DatasetCaptionWindow key={activeDataset?.id ?? "draft"} assets={visibleAssets} renderItem={(asset) => {
                const savedItem = savedItemBySelection.get(asset.id);
                const maskStatus = savedItem ? maskStatusByItemId.get(savedItem.id) : undefined;
                return <DatasetCaptionCard
                  key={asset.id}
                  asset={asset}
                  captionDraft={captionDraftById[asset.id]}
                  namedCaptionDraft={namedCaptionsById[asset.id]}
                  savedItem={savedItem}
                  readinessEntry={readinessByKey?.get(asset.id)}
                  readinessPending={readinessLoading && !readiness}
                  maskSrc={showMaskOverlay && maskStatus?.hasMask ? subjectMaskUrl(maskProjectId, maskStatus) : ""}
                  showEditPairs={showEditPairs}
                  assetsById={assetsById}
                  referenceCap={referenceCap}
                  referenceIds={referenceDraftById[asset.id]}
                  captioning={captioning}
                  handlers={cardHandlers}
                />;
              }} />
            )}
          </div>
        ) : null}
      </section>

      {addDialogOpen ? (
        <DatasetAddDialog
          assets={imageAssets}
          characters={characters}
          importing={importingAssets}
          importProgress={importProgress}
          importError={datasetError}
          onCancelImport={onCancelImport}
          memberIds={selectedAssetIds}
          onAdd={addAssets}
          onClose={() => setAddDialogOpen(false)}
          onImport={handleImport}
          fileAccept="image/*,.txt,text/plain,.json,application/json"
          fileHint="Drag images with caption .txt or .json sidecars here, or"
          initialTab={addDialogTab}
          onTabChange={setAddTab}
        />
      ) : null}
      {moveDialogOpen ? (
        <DatasetMoveDialog
          busy={savingDataset || deletingDataset}
          dataset={activeDataset}
          destinationWorkspaces={destinationWorkspaces}
          dirty={dirty}
          moving={movingDataset}
          onClose={() => setMoveDialogFor(null)}
          onMove={onMoveDataset}
        />
      ) : null}
      {renameFilesDialogOpen ? (
        <DatasetRenameFilesDialog
          disabled={renameFilesDisabled}
          onApply={applyOrderedNames}
          onClose={() => setRenameFilesDialogFor(null)}
          onPrefixChange={setRenamePrefix}
          prefix={renamePrefix}
          renaming={renaming}
        />
      ) : null}
      {referencePickerFor ? (
        <DatasetAddDialog
          assets={imageAssets}
          characters={characters}
          confirmLabel="Add"
          eyebrow="Reference"
          fileAccept="image/*"
          fileHint="Drop files, or"
          importing={importingAssets}
          importProgress={importProgress}
          importError={datasetError}
          onCancelImport={onCancelImport}
          // Never offer the item's own image or a reference it already has.
          memberIds={[referencePickerFor.selectionId, ...(referenceDraftById[referencePickerFor.selectionId] ?? [])]}
          onAdd={(ids) => {
            const result = addItemReferences?.(referencePickerFor.selectionId, ids);
            if (!result?.dropped) {
              if (importingAssets) onCancelImport?.();
              setReferencePickerFor(null);
            }
            return result;
          }}
          onClose={() => {
            if (importingAssets) onCancelImport?.();
            setReferencePickerFor(null);
          }}
          onImport={async (files) => {
            const picker = referencePickerFor;
            const result = await importItemReferences?.(picker.selectionId, files);
            if (result?.complete) setReferencePickerFor((current) => current === picker ? null : current);
            return result;
          }}
          title={`Add reference images to ${referencePickerFor.name}`}
        />
      ) : null}
      {captionDialog ? (
        <DatasetCaptionDialog
          captionLengths={joyCaptionLengths}
          captionTypes={joyCaptionTypes}
          extraOptions={joyCaptionExtraOptions}
          gpuOptions={gpuOptions}
          onChange={updateCaptionSetting}
          onClose={() => setCaptionDialog(null)}
          onRun={runCaptionJob}
          onToggleExtra={toggleCaptionExtraOption}
          promptValue={displayedCaptionPrompt}
          running={captioning}
          modelMissing={captionModelMissing}
          onDownloadModel={onDownloadCaptionModel}
          modelSizeLabel={captionModelSizeLabel}
          modelName={captionModelName}
          loopModel={loopCaptionModel}
          onDownloadLoopModel={onDownloadLoopModel}
          scope={
            captionDialog.type === "item"
              ? {
                  type: "item",
                  name: assetDisplayName(captionDialog.member),
                }
              : captionDialog.type === "flagged"
                ? { type: "flagged", count: captionDialog.itemIds?.length ?? 0 }
                : { type: "all" }
          }
          settings={captionSettings}
        />
      ) : null}
      {promptBatchOpen ? (
        <DatasetPromptBatchDialog
          dataset={activeDataset}
          dirty={dirty}
          onClose={() => setPromptBatchDialogOpen(false)}
          renderThumbnail={renderClusterThumbnail}
        />
      ) : null}
      {parquetDialogOpen ? (
        <>
          {parquetError ? <p className="inline-warning">{parquetError}</p> : null}
          <DatasetParquetImportDialog
            onClose={() => !parquetImporting && setParquetDialogOpen(false)}
            onRun={runParquetImport}
            running={parquetImporting}
          />
        </>
      ) : null}
    </fieldset>
  );
}
