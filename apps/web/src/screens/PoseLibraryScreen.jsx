import { usePageLeaveGuard } from "../hooks/usePageLeaveGuard.js";
import { useMediaTicket } from "../hooks/useMediaTicket.js";
import { isImageUpload } from "../uploadFiles.js";
import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { isAbortError } from "../api.js";
import { posePreviewUrl } from "../api/poses.js";
import { AssetDetail, AssetGrid, FullscreenPreview, EmptyTrashButton } from "../components/assetPanels.jsx";
import { AssetThumbnail } from "../components/assetMedia.jsx";
import { DatasetAddDialog } from "../components/DatasetAddDialog.jsx";
import { ModelAvailabilityGate } from "../components/ModelAvailabilityGate.jsx";
import { useAppLive, useAppStatic } from "../context/AppContext.js";
import { DEFAULT_CAPABILITIES, featureBlock } from "../modelEligibility.js";
import { POSE_DETECT_MODEL_ID } from "../constants.js";
import { downloadOffersFor, modelInstallComplete, poseDetectModelUsable } from "../modelEligibility.js";
import { deletePose, loadPoseAssets, purgePose, savePoses, setPoseStatus, setPoseTags, stagePoseSources } from "../poseLibrary.js";
import { useCaptureLifecycle } from "../useCaptureLifecycle.js";
import { WorkPanel } from "../components/WorkPanel.jsx";
import { appConfirm } from "../appConfirm.jsx";
import { HelpLink } from "../help/HelpLink.jsx";
import { useHelpSubView, useRestoredSubView } from "../help/useHelpSubView.js";
import { poseLibraryHelp } from "./poseLibrary.help.js";

// The Pose Library screen (epic 2282). Two tabs:
//  - "Poses": manage the global pose store — user-created type:"pose" assets in the
//    reserved project, as an image grid + viewer + Trashcan (reusing the shared asset
//    panels). Built-in poses stay bundled (read-only) and surface in the generation
//    pose pickers, not here.
//  - "Create": photo -> DWPose -> categorize -> save (sc-2287).
// The reserved project is hidden from the project switcher, so these assets never
// appear in the Assets/Character views; we address it directly here.
const TABS = [
  ["poses", "Poses"],
  ["create", "Create"],
];

const UNCATEGORIZED = "uncategorized";

// --- Create tab helpers -----------------------------------------------------

function basename(path) {
  return String(path || "")
    .split(/[\\/]/)
    .pop();
}

// Flatten a completed pose_detect job result into per-person candidate cards.
// Each candidate carries everything the save endpoint needs: the cached skeleton
// (jobId + filename), the source dimensions, and the keypoint metadata.
function buildCandidates(job) {
  const out = [];
  const sources = job?.result?.sources ?? [];
  sources.forEach((source, sourceIndex) => {
    (source.poses ?? []).forEach((pose) => {
      out.push({
        key: `${sourceIndex}:${pose.personIndex ?? out.length}`,
        jobId: job.id,
        skeletonFile: basename(pose.skeletonPreview),
        sourceDisplayName: source.displayName ?? basename(source.sourcePath) ?? "image",
        width: source.sourceWidth ?? null,
        height: source.sourceHeight ?? null,
        facing: pose.facing ?? "front",
        pose: {
          personIndex: pose.personIndex ?? 0,
          bbox: pose.bbox ?? null,
          facing: pose.facing ?? "front",
          meanConf: pose.meanConf ?? null,
          keypoints: pose.keypoints ?? [],
          hands: pose.hands ?? [[], []],
          face: pose.face ?? [],
          sourceAspect: source.sourceAspect ?? null,
          sourceAssetId: source.sourceAssetId ?? null,
        },
        keep: true,
        category: "",
        tagsText: "",
      });
    });
  });
  return out;
}

// Two skeletons from the same photo are near-identical, so flag a new candidate as
// a likely duplicate of an existing saved pose (or an earlier candidate in the same
// batch) and start it unkept. Poses are square-canonical, so body keypoints compare
// directly: mean per-point distance in normalized [0,1] space below DUPLICATE_DISTANCE
// = "likely the same pose". Catches same-source / near-identical poses (this is not
// translation/scale-invariant pose-shape matching).
const DUPLICATE_DISTANCE = 0.03;

function keypointDistance(a, b) {
  if (!Array.isArray(a) || !Array.isArray(b)) return Infinity;
  let sum = 0;
  let count = 0;
  const len = Math.min(a.length, b.length, 18);
  for (let i = 0; i < len; i += 1) {
    const pa = a[i];
    const pb = b[i];
    if (!pa || !pb || pa[0] == null || pb[0] == null) continue;
    sum += Math.hypot(pa[0] - pb[0], pa[1] - pb[1]);
    count += 1;
  }
  return count >= 8 ? sum / count : Infinity; // need enough shared points to trust it
}

// Annotate each built candidate with `duplicateOf` (the label of the closest match
// within DUPLICATE_DISTANCE among existing saved poses + earlier candidates) and
// start duplicates unkept so they aren't accidentally re-added.
function annotateDuplicates(built, existingPoses) {
  const existing = (existingPoses ?? [])
    .filter((pose) => !pose.status?.trashed)
    .map((pose) => ({ keypoints: pose.pose?.keypoints ?? [], label: pose.displayName || pose.id }));
  return built.map((candidate, index) => {
    const pool = [
      ...existing,
      ...built.slice(0, index).map((c) => ({ keypoints: c.pose.keypoints, label: c.sourceDisplayName })),
    ];
    let best = null;
    for (const other of pool) {
      const distance = keypointDistance(candidate.pose.keypoints, other.keypoints);
      if (distance < DUPLICATE_DISTANCE && (!best || distance < best.distance)) {
        best = { label: other.label, distance };
      }
    }
    return { ...candidate, duplicateOf: best?.label ?? null, keep: !best };
  });
}

// The "Create" tab body: pick photos (DatasetAddDialog), run DWPose, then review,
// categorize, and save one whole-body pose per detected person to the store.
function PoseCreatePanel({ hidden, categories, onSaved, existingPoses }) {
  useMediaTicket();
  const {
    token,
    activeProject,
    assets = [],
    characters = [],
    requestedGpu,
    models = [],
    macCapabilities = DEFAULT_CAPABILITIES,
    createModelDownloadJob,
    jobAction,
    setActiveView,
  } = useAppStatic();
  const { jobs = [] } = useAppLive();
  const [dialogOpen, setDialogOpen] = useState(false);
  const [sources, setSources] = useState([]); // selected source asset records
  const [candidates, setCandidates] = useState([]);
  const [error, setError] = useState("");
  const [saving, setSaving] = useState(false);
  const [importing, setImporting] = useState(false);

  const existingPosesRef = useRef(existingPoses);
  existingPosesRef.current = existingPoses;
  const { phase, begin, snapshot, current, startJob, invalidate, ownUrl, releaseUrl } = useCaptureLifecycle({
    token, project: activeProject, requestedGpu, jobs, setError,
    failureMessage: "Pose detection failed.",
    onComplete: (job, setPhase) => {
      const built = annotateDuplicates(buildCandidates(job), existingPosesRef.current);
      setCandidates(built);
      setPhase("review");
      if (!built.length) setError("No people were detected in the selected images.");
    },
  });
  const sourcesRef = useRef([]);
  sourcesRef.current = sources;

  // Sources are normalized entries (deduped by `key`): either an asset-backed pick
  // ({kind:"asset", asset, assetId}) or a transient File-Upload ({kind:"upload",
  // path, objectUrl}).
  const mergeSources = useCallback((entries) => {
    setSources((prev) => {
      const seen = new Set(prev.map((source) => source.key));
      return [...prev, ...entries.filter((source) => source && !seen.has(source.key))];
    });
  }, []);

  // File tab: stage each image to the TRANSIENT pose-source area (NOT a workspace
  // asset) — the worker reads it by path and deletes it after detection (epic 2282).
  const handleImport = useCallback(
    async (files) => {
      const images = Array.from(files).filter((file) => isImageUpload(file));
      if (!images.length) return;
      const id = snapshot();
      setImporting(true);
      try {
        const results = await stagePoseSources(token, images);
        if (!current(id)) return;
        const staged = results.filter((result) => result.status === "fulfilled").map((result) => result.value);
        mergeSources(staged.map((src) => ({
          key: src.id, kind: "upload", path: src.path,
          displayName: src.displayName ?? src.file.name ?? "image",
          objectUrl: ownUrl(src.file),
        })));
        const failed = results.find((result) => result.status === "rejected");
        setError(failed ? String(failed.reason?.message ?? failed.reason) : "");
      } catch (err) {
        if (current(id)) setError(String(err?.message ?? err));
      } finally {
        if (current(id)) setImporting(false);
      }
    },
    [token, mergeSources, ownUrl, snapshot, current],
  );

  // Library / Character tabs: resolve the picked ids to asset records.
  const handleAdd = useCallback(
    (selectedIds) => {
      mergeSources(
        selectedIds
          .map((id) => assets.find((asset) => asset.id === id))
          .filter(Boolean)
          .map((asset) => ({
            key: asset.id,
            kind: "asset",
            asset,
            assetId: asset.id,
            displayName: asset.displayName ?? asset.id,
          })),
      );
    },
    [assets, mergeSources],
  );

  const removeSource = (key) => {
    const target = sourcesRef.current.find((source) => source.key === key);
    if (target?.objectUrl) releaseUrl(target.objectUrl);
    setSources((prev) => prev.filter((source) => source.key !== key));
  };

  const generate = useCallback(async () => {
    if (!activeProject || !sources.length) return;
    const id = begin();
    setError("");
    setCandidates([]);
    await startJob(id, "pose_detect", {
      sources: sources.map((source) => source.kind === "upload"
        ? { path: source.path, displayName: source.displayName, temp: true }
        : { assetId: source.assetId, displayName: source.displayName }),
    });
  }, [activeProject, sources, begin, startJob]);

  const updateCandidate = (key, changes) =>
    setCandidates((prev) => prev.map((candidate) => (candidate.key === key ? { ...candidate, ...changes } : candidate)));

  const keepCount = candidates.filter((candidate) => candidate.keep).length;

  // Clear the in-progress create session: revoke staged upload URLs and drop the sources,
  // candidates, phase, and any error. Shared by save (after a successful commit) and the
  // explicit Discard control. Under keep-alive this local state survives a plain nav round
  // trip; a project switch remounts the screen (App keys it on activeProject.id), which is
  // the ONLY reset that fires without going through here.
  const resetSession = useCallback(() => {
    invalidate();
    setSources([]);
    setImporting(false);
    setCandidates([]);
    setError("");
  }, [invalidate]);

  // A completed detection whose per-candidate edits (category / tags / keep) are not yet
  // saved — the destructive-loss surface a nav round trip must preserve and an explicit
  // discard / project switch must confirm-or-reset (sc-11971).
  const hasUnsavedWork = phase === "review" && candidates.length > 0;

  // Explicit, desktop-safe discard of the whole review (sc-11971). Confirms via appConfirm
  // (NOT window.confirm — a no-op in the Tauri WebView) before dropping detected poses +
  // edits, so a completed detection isn't lost on a stray click.
  const discardSessionConfirm = useCallback(() => !hasUnsavedWork || appConfirm({
        title: "Discard detected poses?",
        message: "Discard the detected poses and your category / tag edits? This can't be undone.",
        confirmLabel: "Discard",
        cancelLabel: "Keep editing",
        tone: "danger",
      }), [hasUnsavedWork]);
  usePageLeaveGuard(discardSessionConfirm);

  const discardSession = useCallback(async () => {
    if (hasUnsavedWork) {
      const ok = await discardSessionConfirm();
      if (!ok) return;
    }
    resetSession();
  }, [discardSessionConfirm, hasUnsavedWork, resetSession]);

  const save = useCallback(async () => {
    const keep = candidates.filter((candidate) => candidate.keep);
    if (!keep.length) return;
    setSaving(true);
    setError("");
    try {
      const poses = keep.map((candidate) => ({
        jobId: candidate.jobId,
        skeletonFile: candidate.skeletonFile,
        category: candidate.category.trim() || null,
        tags: candidate.tagsText
          .split(",")
          .map((tag) => tag.trim())
          .filter(Boolean),
        width: candidate.width,
        height: candidate.height,
        pose: candidate.pose,
      }));
      await savePoses(token, poses);
      resetSession();
      onSaved?.();
    } catch (err) {
      setError(String(err?.message ?? err));
    } finally {
      setSaving(false);
    }
  }, [candidates, token, onSaved, resetSession]);

  // DWPose provisioning gate. Since sc-17634 the detector is a Model-Manager install and the
  // worker's resolver is cache-only, so a machine without it could only learn that by firing a
  // pose_detect job and reading its failure ("The DWPose pose detector is not installed …") out of
  // the panel's error line — a dead end, because the Pose Library offers no way to install it.
  // Check the catalog up front and render the same shared download gate the Studios use instead.
  const poseDetectModel = useMemo(
    () => models.find((entry) => entry.id === POSE_DETECT_MODEL_ID),
    [models],
  );
  // Absent entry ⇒ READY, the inverse of the Studios' `Boolean(model) && …`. Two reasons: `models`
  // is [] for the first render (and in contexts that don't supply a catalog at all), so gating on
  // "not found" would flash the gate over a perfectly good install every mount; and an API too old
  // to declare the entry still has a worker that resolves the graphs, so hiding the tab there would
  // remove a working feature. Only a catalog that positively reports missing/incomplete gates.
  const poseDetectReady =
    !poseDetectModel ||
    (modelInstallComplete(poseDetectModel) && poseDetectModelUsable(poseDetectModel, macCapabilities));
  const poseDetectOffers = useMemo(
    () => downloadOffersFor(models, poseDetectModelUsable, macCapabilities),
    [models, macCapabilities],
  );
  const modelDownloadJobs = useMemo(
    () => (jobs ?? []).filter((job) => job.type === "model_download"),
    [jobs],
  );

  return (
    <div aria-labelledby="pose-library-tab-create" hidden={hidden} id="pose-library-panel-create" role="tabpanel">
      {!activeProject ? (
        <div className="empty-panel">Open a workspace to create poses from photos.</div>
      ) : !poseDetectReady ? (
        /* Rendered as a BRANCH rather than as a wrapper around `.pose-create`, so the whole
           create flow (sources, staged uploads, review) is unmounted while the detector is
           missing — there is no half-usable state where photos can be staged for a job that
           cannot run. `ready={false}` is the same card every Studio's gate renders. */
        <ModelAvailabilityGate
          ready={false}
          eyebrow="Required model not installed"
          title="Creating poses from photos needs the DWPose detector"
          description="Pose detection runs locally on the native worker: person boxes plus 133 whole-body keypoints. It’s a one-time install — the same detector also powers OpenPose control conditioning, ControlNet pose training and catalog pose analysis."
          offers={poseDetectOffers}
          downloadJobs={modelDownloadJobs}
          onDownload={createModelDownloadJob}
          onOpenModels={setActiveView ? () => setActiveView("Models") : undefined}
          onOpenQueue={setActiveView ? () => setActiveView("Queue") : undefined}
          onCancelJob={jobAction ? (job) => jobAction(job, "cancel") : undefined}
        />
      ) : (
        <div className="pose-create">
          {error ? <p className="inline-warning">{error}</p> : null}

          <div className="toolbar">
            <button onClick={() => setDialogOpen(true)} type="button">
              Add images
            </button>
            <button
              className="primary-action"
              disabled={!sources.length || importing || phase === "detecting"}
              onClick={generate}
              type="button"
            >
              {phase === "detecting"
                ? "Detecting…"
                : `Generate poses${sources.length ? ` (${sources.length})` : ""}`}
            </button>
          </div>

          {sources.length ? (
            <div className="dataset-add-grid">
              {sources.map((source) => (
                <div className="dataset-add-card" key={source.key}>
                  {source.kind === "upload" ? (
                    <img alt="" src={source.objectUrl} />
                  ) : (
                    <AssetThumbnail asset={source.asset} />
                  )}
                  <span>{source.displayName}</span>
                  <button onClick={() => removeSource(source.key)} type="button">
                    Remove
                  </button>
                </div>
              ))}
            </div>
          ) : (
            <div className="empty-panel">Add one or more photos, then generate whole-body pose skeletons.</div>
          )}

          {phase === "review" && candidates.length ? (
            <>
              <div className="toolbar">
                <p className="eyebrow">
                  Review {candidates.length} candidate{candidates.length === 1 ? "" : "s"} — {keepCount} kept
                </p>
                {hasUnsavedWork ? (
                  <span className="library-unsaved-badge" role="status" title="You have unsaved detected poses">
                    <span className="library-unsaved-dot" aria-hidden="true" />
                    Unsaved
                  </span>
                ) : null}
                <button disabled={saving} onClick={discardSession} type="button">
                  Discard all
                </button>
                <button className="primary-action" disabled={!keepCount || saving} onClick={save} type="button">
                  {saving ? "Saving…" : `Save ${keepCount} pose${keepCount === 1 ? "" : "s"}`}
                </button>
              </div>
              <datalist id="pose-category-suggestions">
                {categories.map((category) => (
                  <option key={category} value={category} />
                ))}
              </datalist>
              {/* Reuse the shared selectable-image grid (DatasetAddDialog convention):
                  the skeleton <img> is bounded by `.dataset-add-card img`, and the
                  `selected` ring marks candidates kept for saving. */}
              <div className="dataset-add-grid">
                {candidates.map((candidate) => (
                  <div
                    className={candidate.keep ? "dataset-add-card selected" : "dataset-add-card"}
                    key={candidate.key}
                  >
                    <img
                      alt={`Pose skeleton from ${candidate.sourceDisplayName}`}
                      src={posePreviewUrl(candidate.jobId, candidate.skeletonFile)}
                    />
                    <span>
                      {candidate.sourceDisplayName} · {candidate.facing}
                    </span>
                    {candidate.duplicateOf ? (
                      <span className="inline-warning">Possible duplicate of {candidate.duplicateOf}</span>
                    ) : null}
                    <label>
                      Category
                      <input
                        list="pose-category-suggestions"
                        onChange={(event) => updateCandidate(candidate.key, { category: event.target.value })}
                        placeholder="e.g. standing"
                        value={candidate.category}
                      />
                    </label>
                    <label>
                      Tags
                      <input
                        onChange={(event) => updateCandidate(candidate.key, { tagsText: event.target.value })}
                        placeholder="comma, separated"
                        value={candidate.tagsText}
                      />
                    </label>
                    <button onClick={() => updateCandidate(candidate.key, { keep: !candidate.keep })} type="button">
                      {candidate.keep ? "Discard" : "Keep"}
                    </button>
                  </div>
                ))}
              </div>
            </>
          ) : null}

          {dialogOpen ? (
            <DatasetAddDialog
              assets={assets}
              characters={characters}
              eyebrow="Create poses"
              fileAccept="image/*"
              fileHint="Drag photos here, or"
              importing={importing}
              memberIds={sources.filter((source) => source.kind === "asset").map((source) => source.assetId)}
              onAdd={handleAdd}
              onClose={() => setDialogOpen(false)}
              onImport={handleImport}
              title="Add photos"
            />
          ) : null}
        </div>
      )}
    </div>
  );
}

export function PoseLibraryScreen() {
  const { token, macCapabilities = DEFAULT_CAPABILITIES } = useAppStatic();
  // Photo→skeleton pose detection surface gating from served capabilities.
  const macPoseDetectBlock = featureBlock(macCapabilities, "poseFromPhoto");
  // Back from Help returns to this tab and the trashcan view (E4).
  const restoredTab = useRestoredSubView(poseLibraryHelp, "tab");
  const restoredCollection = useRestoredSubView(poseLibraryHelp, "collection");
  const [activeTab, setActiveTab] = useState(restoredTab ?? "poses");
  const [poses, setPoses] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [selectedId, setSelectedId] = useState(null);
  const [previewId, setPreviewId] = useState(null);
  const [assetMode, setAssetMode] = useState(restoredCollection ?? "assets");
  const [categoryFilter, setCategoryFilter] = useState("all");
  useHelpSubView(poseLibraryHelp, {
    collection: activeTab === "poses" && assetMode === "trashcan" ? "trashcan" : null,
    tab: activeTab,
  });

  const refresh = useCallback(
    async (signal) => {
      try {
        setLoading(true);
        const items = await loadPoseAssets(token, signal ? { signal } : {});
        if (signal?.aborted) return;
        setPoses(items);
        setError("");
      } catch (err) {
        if (signal?.aborted || isAbortError(err)) return;
        setError(String(err?.message ?? err));
      } finally {
        if (!signal?.aborted) setLoading(false);
      }
    },
    [token],
  );

  useEffect(() => {
    const controller = new AbortController();
    refresh(controller.signal);
    return () => controller.abort();
  }, [refresh]);

  // Mutations target the reserved project (asset.projectId) and refetch locally — the
  // app-level asset mutators refresh the *active* project, not this one.
  const updateAssetStatus = useCallback(
    async (asset, changes) => {
      await setPoseStatus(token, asset, changes);
      await refresh();
    },
    [token, refresh],
  );
  const updateAssetTags = useCallback(
    async (asset, tags) => {
      await setPoseTags(token, asset, tags);
      await refresh();
    },
    [token, refresh],
  );
  const deleteAsset = useCallback(
    async (asset) => {
      await deletePose(token, asset);
      await refresh();
    },
    [token, refresh],
  );
  const purgeAsset = useCallback(
    async (asset) => {
      await purgePose(token, asset);
      await refresh();
    },
    [token, refresh],
  );

  const categoryOf = (asset) => asset.pose?.category || UNCATEGORIZED;
  const categories = useMemo(() => [...new Set(poses.map(categoryOf))].sort(), [poses]);
  const availableTags = useMemo(
    () => [...new Set(poses.flatMap((asset) => (Array.isArray(asset.tags) ? asset.tags : [])))].sort(),
    [poses],
  );

  const inFilter = (asset) => categoryFilter === "all" || categoryOf(asset) === categoryFilter;
  const inMode = (asset) => (assetMode === "trashcan" ? Boolean(asset.status?.trashed) : !asset.status?.trashed);
  const visible = poses.filter((asset) => inFilter(asset) && inMode(asset));
  const trashedInView = poses.filter((asset) => inFilter(asset) && asset.status?.trashed);
  const selected = poses.find((asset) => asset.id === selectedId) ?? null;
  // Single click selects (side detail); preview opens the shared fullscreen modal —
  // same larger view as the rest of the asset library. Arrows step the visible set.
  const onPreview = (asset) => setPreviewId(asset.id);
  const previewAsset = poses.find((asset) => asset.id === previewId) ?? null;
  const previewIndex = visible.findIndex((asset) => asset.id === previewId);
  const previousAsset = previewIndex > 0 ? visible[previewIndex - 1] : null;
  const nextAsset = previewIndex >= 0 && previewIndex < visible.length - 1 ? visible[previewIndex + 1] : null;

  // Group the visible poses by category for the grid (category + tags shown per tile).
  const groups = useMemo(() => {
    const byCategory = new Map();
    for (const asset of visible) {
      const key = categoryOf(asset);
      if (!byCategory.has(key)) byCategory.set(key, []);
      byCategory.get(key).push(asset);
    }
    return [...byCategory.entries()].sort(([a], [b]) => a.localeCompare(b));
  }, [visible]);

  return (
    <section className="page-frame library-surface pose-library-surface">
      <WorkPanel>
        <div className="segmented-control" role="tablist" aria-label="Pose Library sections">
          {TABS.map(([id, label]) => {
            const macBlock = id === "create" ? macPoseDetectBlock : null;
            return (
              <button
                aria-controls={`pose-library-panel-${id}`}
                aria-selected={activeTab === id}
                className={activeTab === id ? "active" : ""}
                disabled={Boolean(macBlock)}
                id={`pose-library-tab-${id}`}
                key={id}
                onClick={() => setActiveTab(id)}
                role="tab"
                title={macBlock ? macBlock.text : undefined}
                type="button"
              >
                {label}
              </button>
            );
          })}
        </div>
      </WorkPanel>

      <div
        aria-labelledby="pose-library-tab-poses"
        hidden={activeTab !== "poses"}
        id="pose-library-panel-poses"
        role="tabpanel"
      >
        <div className="toolbar">
          <select
            aria-label="Pose category"
            onChange={(event) => setCategoryFilter(event.target.value)}
            value={categoryFilter}
          >
            <option value="all">All categories</option>
            {categories.map((category) => (
              <option key={category} value={category}>
                {category}
              </option>
            ))}
          </select>
          <div className="segmented-control" role="group" aria-label="Pose collection">
            <button className={assetMode === "assets" ? "active" : ""} onClick={() => setAssetMode("assets")} type="button">
              Poses
            </button>
            <button
              className={assetMode === "trashcan" ? "active" : ""}
              onClick={() => setAssetMode("trashcan")}
              type="button"
            >
              Trashcan
            </button>
          </div>
          {assetMode === "trashcan" ? (
            <EmptyTrashButton assets={trashedInView} purgeAsset={purgeAsset} />
          ) : null}
        </div>

        {error ? <p className="inline-warning">Pose library unavailable: {error}</p> : null}

        <div className="library-layout">
          <div className="pose-library-grids">
            {loading && !poses.length ? (
              <div className="empty-panel">Loading poses…</div>
            ) : !visible.length ? (
              <div className="empty-panel">
                {assetMode === "trashcan" ? (
                  "Trashcan is empty."
                ) : (
                  <>
                    No saved poses yet — create some from photos in the Create tab.{" "}
                    <HelpLink anchor="create" topic="pose-library">How to create poses</HelpLink>
                  </>
                )}
              </div>
            ) : (
              groups.map(([category, items]) => (
                <div className="pose-category" key={category}>
                  <p className="eyebrow">
                    {category} <span className="muted">({items.length})</span>
                  </p>
                  <AssetGrid
                    assets={items}
                    onPreview={onPreview}
                    selectedAsset={selected}
                    setSelectedAssetId={setSelectedId}
                  />
                </div>
              ))
            )}
          </div>
          <AssetDetail
            asset={selected}
            deleteAsset={deleteAsset}
            purgeAsset={purgeAsset}
            onPreview={onPreview}
            updateAssetStatus={updateAssetStatus}
            updateAssetTags={updateAssetTags}
            availableTags={availableTags}
          />
        </div>
      </div>

      <PoseCreatePanel
        categories={categories.filter((category) => category !== UNCATEGORIZED)}
        existingPoses={poses}
        hidden={activeTab !== "create"}
        onSaved={() => {
          setActiveTab("poses");
          refresh();
        }}
      />

      {previewAsset ? (
        <FullscreenPreview
          asset={previewAsset}
          deleteAsset={deleteAsset}
          purgeAsset={purgeAsset}
          updateAssetStatus={updateAssetStatus}
          onClose={() => setPreviewId(null)}
          onPreviewAsset={(asset) => setPreviewId(asset.id)}
          previousAsset={previousAsset}
          nextAsset={nextAsset}
        />
      ) : null}
    </section>
  );
}
