import { assetMatchesSearch } from "../assetSearch.js";
import React, { useLayoutEffect, useMemo, useState } from "react";
import { AssetBatchModal, AssetSelectionBar, useAssetBatch } from "../assetBatch.jsx";
import { foldUpscaledAssetVariants } from "../assetVariants.js";
import { AssetDetail, AssetGrid, EmptyTrashButton } from "../components/assetPanels.jsx";
import { useAudioTakePlayer } from "../components/audioTakeParts.jsx";
import { isLibraryAsset, terminalStatuses } from "../constants.js";
import { useAppStatic, useAppLive } from "../context/AppContext.js";
import { WorkPanel } from "../components/WorkPanel.jsx";
import { HelpLink } from "../help/HelpLink.jsx";
import { useHelpSubView, useRestoredSubView } from "../help/useHelpSubView.js";
import { libraryHelp } from "./library.help.js";
import { recordStartupMark } from "../startupTiming.js";

export function LibraryScreen() {
  const {
    activeProject,
    requestedGpu,
    assets,
    assetsReady = false,
    assetsLoading = false,
    assetsError = "",
    imageModels = [],
    createVqaJob,
    deleteAsset,
    purgeAsset,
    purgeAssets,
    characters = [],
    moveAssetToCharacter,
    importAsset,
    setPreviewAsset,
    sendAssetToImage,
    sendAssetToVideo,
    selectedAsset,
    setSelectedAssetId,
    setActiveView,
    updateAssetStatus,
    updateAssetTags,
    audioModels = [],
  } = useAppStatic();
  const { jobs = [] } = useAppLive();
  useLayoutEffect(() => {
    if (assetsReady) {
      recordStartupMark("assets-ready-render");
    }
  }, [assetsReady]);
  // Shared multi-select + batch toolbar (selection state, fan-out, Discard/Move).
  const batch = useAssetBatch();
  // ONE audio transport for the screen (sc-14391): the grid tiles and the detail stage drive
  // the same element, so playing a clip from either surface stops whatever was playing.
  const audioPlayer = useAudioTakePlayer();
  // Bind the fullscreen preview to the currently filtered library view so
  // navigation stays inside the same type/tag/trash scope the user is browsing.
  const onPreview = (asset) => setPreviewAsset(asset, visibleAssets);
  const onSendImage = (asset) => sendAssetToImage(asset);
  const onSendVideo = (asset) => sendAssetToVideo(asset);
  const onSendEditor = (asset) => {
    setSelectedAssetId(asset.id);
    setActiveView("Editor");
  };
  const vqaEnabled = Boolean(createVqaJob) && imageModels.some((model) => (model.capabilities ?? []).includes("vqa"));
  const [typeFilter, setTypeFilter] = useState("all");
  const [tagFilter, setTagFilter] = useState("all");
  const [searchQuery, setSearchQuery] = useState("");
  const [showRejected, setShowRejected] = useState(false);
  // Back from Help returns to this collection (assets or the trashcan) (E4).
  const restoredCollection = useRestoredSubView(libraryHelp, "collection");
  const [assetMode, setAssetMode] = useState(restoredCollection ?? "assets");
  const [isImporting, setIsImporting] = useState(false);
  useHelpSubView(libraryHelp, {
    dialog: batch.batchOpen ? "batch" : null,
    selection: batch.selectedAssetIds.size ? "batch" : null,
    collection: assetMode,
  });
  // Free-text search over prompt + tags. Normalized once here; the matcher expects it
  // pre-lowercased/trimmed and treats an empty needle as "match everything".
  const searchNeedle = searchQuery.trim().toLowerCase();
  // Asset Library hygiene (sc-2024 / sc-8339): show only studio-generated and uploaded
  // media via a positive origin allow-list (isLibraryAsset). Character Studio outputs,
  // Pose/Key Point library assets, and any future/foreign origin stay out by default —
  // a single `!== "character_studio"` exclusion let everything else leak in. On this route
  // the shared feed is the server's `scope=library` listing (`assetCatalogScopeForRoute`),
  // but it is a superset — and stays the full catalog once another route has widened it —
  // so the authoritative `origin` allow-list is still applied here.
  // Dataset images never reach the Library — they are stored outside the indexed folders.
  const libraryAssets = useMemo(() => assets.filter(isLibraryAsset), [assets]);
  const visibleAssets = useMemo(() => foldUpscaledAssetVariants(libraryAssets.filter((asset) => {
    if (typeFilter !== "all" && asset.type !== typeFilter) {
      return false;
    }
    if (!showRejected && asset.status?.rejected) {
      return false;
    }
    if (assetMode === "trashcan" && !asset.status?.trashed) {
      return false;
    }
    if (assetMode === "assets" && asset.status?.trashed) {
      return false;
    }
    if (tagFilter !== "all" && !(asset.tags ?? []).includes(tagFilter)) {
      return false;
    }
    if (!assetMatchesSearch(asset, searchNeedle)) {
      return false;
    }
    return true;
  })), [libraryAssets, typeFilter, showRejected, assetMode, tagFilter, searchNeedle]);
  // Detail-sidebar selection, scoped to the Library (sc-8339). The global `selectedAsset`
  // falls back to the most-recent asset across ALL studios, so without scoping the panel
  // can show a freshly generated Character Studio image instead of a library asset. Keep
  // the global selection only when it is itself a library asset (even if the current
  // tag/type filter hides it) within the current Assets/Trashcan collection;
  // otherwise fall back to the most-recent visible asset —
  // never a non-library (e.g. character) asset.
  const librarySelectedAsset =
    libraryAssets.find((asset) => asset.id === selectedAsset?.id &&
      Boolean(asset.status?.trashed) === (assetMode === "trashcan")) ?? visibleAssets[0] ?? null;
  const assetVqaJobs = librarySelectedAsset
    ? jobs.filter((job) => job.type === "image_vqa" && job.payload?.sourceAssetId === librarySelectedAsset.id)
    : [];
  const vqaEntries = assetVqaJobs
    .filter((job) => job.status === "completed" && job.result?.answer)
    .map((job) => ({
      jobId: job.id,
      question: job.result?.question ?? job.payload?.question ?? "",
      answer: job.result.answer,
    }));
  const vqaPending = assetVqaJobs.some((job) => !terminalStatuses.has(job.status));
  // All discarded assets within the current type/tag filters — the exact scope
  // the "Empty Trash" button purges (unfolded, so folded variants go too).
  const trashedInView = useMemo(() => libraryAssets.filter((asset) => {
    if (typeFilter !== "all" && asset.type !== typeFilter) {
      return false;
    }
    if (tagFilter !== "all" && !(asset.tags ?? []).includes(tagFilter)) {
      return false;
    }
    if (!assetMatchesSearch(asset, searchNeedle)) {
      return false;
    }
    return Boolean(asset.status?.trashed);
  }), [libraryAssets, typeFilter, tagFilter, searchNeedle]);

  async function handleImport(event) {
    const input = event.currentTarget;
    const [file] = input.files;
    if (!file) {
      return;
    }
    setIsImporting(true);
    try {
      await importAsset(file);
    } catch {
      // importAsset owns the user-facing request error; always restore this
      // screen's file control even when an injected importer rejects.
    } finally {
      setIsImporting(false);
      input.value = "";
    }
  }

  const { imageCount, videoCount, uploadCount } = useMemo(() => ({
    imageCount: libraryAssets.filter((asset) => asset.type === "image").length,
    videoCount: libraryAssets.filter((asset) => asset.type === "video").length,
    uploadCount: libraryAssets.filter((asset) => asset.type === "upload").length,
  }), [libraryAssets]);
  const availableTags = useMemo(() => [...new Set(libraryAssets.flatMap((asset) => (Array.isArray(asset.tags) ? asset.tags : [])))].sort(), [libraryAssets]);

  return (
    <section className="page-frame library-surface">
      <WorkPanel>
        <div className="toolbar">
          <label className="file-upload-button">
            {/* Audio since sc-18650: `ProjectStore::import_asset` accepts `audio/*` and normalizes
                the upload to the PCM-16 WAV every audio consumer reads, so the Library's own Import
                button admits the same set the server does. */}
            <input accept="image/*,video/*,audio/*" disabled={isImporting} onChange={handleImport} type="file" />
            {isImporting ? "Importing..." : "Import"}
          </label>
          <input
            type="search"
            aria-label="Search assets"
            placeholder="Search name, prompt, or tags…"
            value={searchQuery}
            onChange={(event) => setSearchQuery(event.target.value)}
          />
          {searchNeedle ? (
            <button
              type="button"
              disabled={!visibleAssets.length}
              onClick={() => batch.selectAll(visibleAssets.map((asset) => asset.id))}
            >
              Select all ({visibleAssets.length})
            </button>
          ) : null}
          <select aria-label="Asset type" onChange={(event) => setTypeFilter(event.target.value)} value={typeFilter}>
            <option value="all">All media</option>
            <option value="image">Images</option>
            <option value="vector">Vectors</option>
            <option value="depth">Depth maps</option>
            <option value="tensor">Tensor artifacts</option>
            <option value="video">Videos</option>
            <option value="audio">Audio</option>
            <option value="upload">Uploads</option>
            <option value="render">Renders</option>
          </select>
          <select aria-label="Asset tag" onChange={(event) => setTagFilter(event.target.value)} value={tagFilter}>
            <option value="all">All tags</option>
            {availableTags.map((tag) => (
              <option key={tag} value={tag}>
                {tag}
              </option>
            ))}
          </select>
          <label className="checkline">
            <input checked={showRejected} onChange={(event) => setShowRejected(event.target.checked)} type="checkbox" />
            Rejected
          </label>
          <div className="segmented-control" role="group" aria-label="Asset collection">
            <button className={assetMode === "assets" ? "active" : ""} onClick={() => setAssetMode("assets")} type="button">
              Assets
            </button>
            <button className={assetMode === "trashcan" ? "active" : ""} onClick={() => setAssetMode("trashcan")} type="button">
              Trashcan
            </button>
          </div>
          {assetMode === "trashcan" ? (
            <EmptyTrashButton assets={trashedInView} purgeAsset={purgeAsset} purgeAssets={purgeAssets} />
          ) : null}
        </div>
        <div className="stat-strip">
          <div className="stat-chip">
            <span className="stat-chip-label">Project</span>
            <span className="stat-chip-value">{activeProject?.name ?? "—"}</span>
          </div>
          <div className="stat-chip">
            <span className="stat-chip-label">Assets</span>
            <span className="stat-chip-value">{libraryAssets.length} total</span>
          </div>
          <div className="stat-chip">
            <span className="stat-chip-label">Images</span>
            <span className="stat-chip-value">{imageCount}</span>
          </div>
          <div className="stat-chip">
            <span className="stat-chip-label">Clips</span>
            <span className="stat-chip-value">{videoCount + uploadCount}</span>
          </div>
        </div>
      </WorkPanel>

      <AssetSelectionBar batch={batch} showDiscard={assetMode === "assets"} />

      {assetsLoading ? (
        <div className="empty-panel" role="status">Loading assets…</div>
      ) : assetsError ? (
        <div className="empty-panel error-text" role="alert">
          Couldn&apos;t load assets: {assetsError}
        </div>
      ) : (
        <div className="library-layout">
          <AssetGrid
            audioPlayer={audioPlayer}
            assets={visibleAssets}
            empty={
              <>
                No assets in this view.{" "}
                <HelpLink anchor="import-search-and-filters" topic="assets">Finding and importing assets</HelpLink>
              </>
            }
            onPreview={onPreview}
            selectedAsset={librarySelectedAsset}
            setSelectedAssetId={setSelectedAssetId}
            selectedIds={batch.selectedAssetIds}
            onToggleSelect={batch.toggleSelect}
          />
          <AssetDetail
            audioPlayer={audioPlayer}
            asset={librarySelectedAsset}
            deleteAsset={deleteAsset}
            purgeAsset={purgeAsset}
            onPreview={onPreview}
            onSendImage={onSendImage}
            onSendVideo={onSendVideo}
            onSendEditor={onSendEditor}
            characters={characters}
            onMoveToCharacter={moveAssetToCharacter ?? null}
            updateAssetStatus={updateAssetStatus}
            updateAssetTags={updateAssetTags}
            tagEditingDisabled={batch.bulkAction === "tag"}
            availableTags={availableTags}
            vqaEnabled={vqaEnabled}
            vqaEntries={vqaEntries}
            vqaPending={vqaPending}
            vqaProject={activeProject}
            vqaRequestedGpu={requestedGpu}
            audioModels={audioModels}
            createVqaJob={createVqaJob}
            onEstimateDepth={
              batch.depthAvailability?.available ? (asset) => batch.openBatchWith([asset.id], "depth") : null
            }
          />
        </div>
      )}

      <AssetBatchModal batch={batch} />
    </section>
  );
}
