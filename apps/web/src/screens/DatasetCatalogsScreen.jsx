import { CatalogVideoQualityControls, CatalogVideoQualityDetails, CatalogVideoQualityFilter } from "./CatalogVideoQuality.jsx";
import { CatalogVideoShotEditor, formatCatalogVideoTime } from "./CatalogVideoShotEditor.jsx";
import { useMediaTicket } from "../hooks/useMediaTicket.js";
import { catalogsApi } from "../api/catalogsResources.js";
import { projectsApi } from "../api/projectsResources.js";
import { systemApi } from "../api/systemResources.js";
import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { isAbortError } from "../api.js";
import { catalogThumbnailUrl } from "../api/catalogsMedia.js";
import { appConfirm } from "../appConfirm.jsx";
import { Icon } from "../components/Icons.jsx";
import { CatalogImageShortlist } from "./CatalogImageShortlist.jsx";
import { CatalogVideoDataset } from "./CatalogVideoDataset.jsx";
import { CatalogVideoCaption } from "./CatalogVideoCaption.jsx";
import { RequiredModelsNotice } from "../components/RequiredModelsNotice.jsx";
import { HelpLink } from "../help/HelpLink.jsx";
import { useHelpSubView } from "../help/useHelpSubView.js";
import { datasetCatalogsHelp } from "./datasetCatalogs.help.js";
import { PERSON_DETECT_MODEL_ID, POSE_DETECT_MODEL_ID } from "../constants.js";
import { missingRequiredModels } from "../modelEligibility.js";
import { useAppStatic } from "../context/AppContext.js";
import { useScreenActive } from "../context/ScreenActiveContext.js";
import { formatBytes } from "../formatting.js";
import { isDesktop, tauriInvoke } from "../runtime.js";
import { persistNavigationPreferences } from "../uiPreferences.js";

const LOCAL_IMAGE_SOURCE_KIND = "local_images";
const LOCAL_VIDEO_SOURCE_KIND = "local_videos";
const isLocalSource = (kind) => kind === LOCAL_IMAGE_SOURCE_KIND || kind === LOCAL_VIDEO_SOURCE_KIND;

const EMPTY_CREATE = {
  name: "",
  path: "",
  sourceKind: "parquet",
  sourcePath: "",
};

const DEFAULT_ANALYZER_SETTINGS = {
  structuredAnalysisEnabled: true,
  visionAnalysisEnabled: false,
  semanticEmbeddingsEnabled: false,
  thresholds: {
    personMinConfidence: 0.25,
    faceMinConfidence: 0.65,
    poseMinKeypointConfidence: 0.3,
    prominentFrameFraction: 0.2,
    frameEdgeMargin: 0.01,
    minPoseCoverage: 0.72,
  },
};

const ANALYZER_THRESHOLD_FIELDS = [
  ["personMinConfidence", "Person confidence", 1],
  ["faceMinConfidence", "Face confidence", 1],
  ["poseMinKeypointConfidence", "Pose keypoint confidence", null],
  ["prominentFrameFraction", "Prominent frame fraction", 1],
  ["frameEdgeMargin", "Frame edge margin", 0.25],
  ["minPoseCoverage", "Minimum pose coverage", 1],
];

function analyzerSettings(value) {
  return {
    ...DEFAULT_ANALYZER_SETTINGS,
    ...(value ?? {}),
    thresholds: {
      ...DEFAULT_ANALYZER_SETTINGS.thresholds,
      ...(value?.thresholds ?? {}),
    },
  };
}

function safeCatalogError(error, action) {
  if (error?.code === "catalog_analyzer_config_conflict") {
    return "Analyzer settings changed in another session. Refresh and try again.";
  }
  const message = String(error?.message ?? "").toLowerCase();
  if (message.includes("not found")) return "That catalog is no longer attached. Refresh the list and try again.";
  if (message.includes("already")) return "That folder is already attached as a catalog.";
  if (error?.code === "catalog_source_overlap") return "Choose a catalog folder outside the read-only source and its parent folders.";
  if (error?.code === "catalog_review_out_of_date") return "The source or bulk review changed. Refresh the catalog and try again.";
  if (message.includes("absolute")) return "Choose or enter an absolute folder path.";
  if (message.includes("incompatible")) return "This catalog was created by an incompatible SceneWorks version.";
  if (message.includes("corrupt") || message.includes("invalid")) {
    return "The catalog metadata is invalid or damaged. Its files were not changed.";
  }
  return `Could not ${action}. Try again or check the API logs for details.`;
}

function processingLabel(state) {
  return {
    idle: "Idle",
    running: "Running",
    paused: "Paused",
    completed: "Complete",
    failed: "Needs attention",
  }[state] ?? "Unknown";
}

function count(value) {
  return Number(value ?? 0).toLocaleString();
}

function CatalogListItem({ catalog, selected, onSelect }) {
  const processing = catalog.processing ?? {};
  const kind = catalog.sourceConfig?.kind;
  const local = isLocalSource(kind);
  return (
    <button
      aria-current={selected ? "true" : undefined}
      className={`catalog-list-item${selected ? " selected" : ""}`}
      onClick={() => onSelect(catalog.id)}
      type="button"
    >
      <span className="catalog-list-main">
        <strong>{catalog.name}</strong>
        <span className="catalog-path" title={String(catalog.path ?? "")}>{String(catalog.path ?? "Path unavailable")}</span>
      </span>
      <span className={`catalog-state catalog-state--${processing.state ?? "unknown"}`}>
        {catalog.availability === "available" ? processingLabel(processing.state) : "Unavailable"}
      </span>
      <span className="catalog-list-metrics">
        {count(catalog.counts?.recordCount)} {kind === LOCAL_VIDEO_SOURCE_KIND ? "shots" : local ? "images" : "rows"}
        <span aria-hidden="true"> · </span>
        {count(catalog.counts?.processedCount)} {local ? "scanned" : "analyzed"}
        <span aria-hidden="true"> · </span>
        {formatBytes(catalog.storage?.totalBytes)}
      </span>
    </button>
  );
}

function Progress({ catalog }) {
  const processing = catalog.processing ?? {};
  const desiredState = catalog.processingControl?.desiredState ?? "running";
  const candidates = Number(processing.candidateCount ?? 0);
  const processed = Number(processing.processedCount ?? 0);
  const percent =
    processing.state === "completed"
      ? 100
      : candidates > processed
        ? Math.min(100, Math.round((processed / candidates) * 100))
        : processing.state === "idle" && processed === 0
          ? 0
          : null;
  const progressLabel =
    percent === null ? `${count(processed)} processed; total unknown` : `${percent}% processed`;
  return (
    <section className="catalog-detail-section" aria-labelledby="catalog-progress-title">
      <div className="catalog-section-heading">
        <h3 id="catalog-progress-title">Processing</h3>
        <span className={`catalog-state catalog-state--${processing.state ?? "unknown"}`}>
          {processingLabel(processing.state)}
        </span>
      </div>
      <div
        aria-label={progressLabel}
        aria-valuemax="100"
        aria-valuemin="0"
        aria-valuenow={percent ?? undefined}
        className={`catalog-progress${percent === null ? " catalog-progress--indeterminate" : ""}`}
        role="progressbar"
      >
        <span style={percent === null ? undefined : { width: `${percent}%` }} />
      </div>
      <div className="catalog-metric-grid">
        <span><strong>{count(processing.candidateCount)}</strong>Candidates</span>
        <span><strong>{count(processing.processedCount)}</strong>Processed</span>
        <span><strong>{count(processing.acceptedCount)}</strong>Accepted</span>
        <span><strong>{count(processing.rejectedCount)}</strong>Rejected</span>
        <span><strong>{count(processing.errorCount)}</strong>Errors</span>
      </div>
      {processing.message ? (
        <p className={processing.state === "failed" || processing.errorCount ? "notice error" : "muted"}>
          {processing.message}
        </p>
      ) : null}
      {processing.state === "running" && desiredState === "paused" ? (
        <p className="muted">Pause requested. The active processor will stop after its current bounded batch.</p>
      ) : null}
      {processing.state === "paused" && desiredState === "running" ? (
        <p className="muted">Resume requested. Actual processing remains paused until a processor picks it up.</p>
      ) : null}
      <p className="field-hint">
        Updated {processing.updatedAt ? new Date(processing.updatedAt).toLocaleString() : "—"}
      </p>
    </section>
  );
}

const PRIMARY_CURATION = {
  text: "",
  medium: "photograph",
  personCount: "1",
  faceCount: "",
  fullBody: false,
  qualifiedSingleFullBody: true,
  cropState: "",
  poseCoverage: "",
  subjectSize: "",
  availability: "available",
  reviewDecision: "",
  qualityFinding: "",
  qualityGroup: "",
  minConfidence: "",
  minWidth: "",
  maxWidth: "",
  minHeight: "",
  maxHeight: "",
  seed: "14959",
  deduplicate: true,
};
const LOCAL_CURATION = {
  ...PRIMARY_CURATION,
  medium: "",
  personCount: "",
  qualifiedSingleFullBody: false,
  availability: "",
  seed: "",
  deduplicate: false,
};
const REVIEW_DECISIONS = [
  ["include", "Keep"], ["exclude", "Reject"], ["default", "Clear decision"],
];
const REVIEW_KEYS = { k: "include", r: "exclude", u: "default" };

const MAX_SAFE_INTEGER_SEED = 9_007_199_254_740_991;

function materializationKey(catalogId) {
  return globalThis.crypto?.randomUUID?.() ?? `catalog-${catalogId}-${Date.now()}`;
}

function curationBody(query, cursor = null) {
  const filters = [];
  for (const [field, value] of [
    ["medium", query.medium],
    ["personCount", query.personCount],
    ["faceCount", query.faceCount],
    ["cropState", query.cropState],
    ["poseCoverage", query.poseCoverage],
    ["subjectSize", query.subjectSize],
    ["availability", query.availability],
    ["reviewDecision", query.reviewDecision],
    ["videoQualityGroup", query.qualityGroup],
  ]) {
    if (String(value).trim()) filters.push({ field, values: [String(value).trim()] });
  }
  if (query.qualityFinding.startsWith("status:")) {
    filters.push({ field: "videoQualityStatus", values: [query.qualityFinding.slice(7)] });
  } else if (query.qualityFinding.startsWith("audio:")) {
    filters.push({ field: "videoQualityAudioState", values: [query.qualityFinding.slice(6)] });
  } else if (query.qualityFinding) {
    filters.push({ field: `videoQuality.${query.qualityFinding}`, values: ["true"] });
  }
  if (query.fullBody) filters.push({ field: "fullBody", values: ["true"] });
  if (query.qualifiedSingleFullBody) {
    filters.push({ field: "qualifiedSingleFullBody", values: ["true"] });
  }
  const numeric = (value) => String(value).trim() ? Number(value) : null;
  return {
    cursor,
    limit: 48,
    filters,
    text: query.text.trim(),
    minWidth: numeric(query.minWidth),
    maxWidth: numeric(query.maxWidth),
    minHeight: numeric(query.minHeight),
    maxHeight: numeric(query.maxHeight),
    minAnalyzerConfidence: numeric(query.minConfidence),
    sampleSeed: String(query.seed).trim() ? Number(query.seed) : null,
    deduplicate: query.deduplicate,
    includeTotal: cursor === null,
  };
}

function curationFromSaved(saved) {
  const filters = Object.fromEntries(
    (saved?.filters ?? []).map((filter) => [filter.field, filter.values?.[0] ?? ""]),
  );
  return {
    ...PRIMARY_CURATION,
    text: saved?.text ?? "",
    medium: filters.medium ?? "",
    personCount: filters.personCount ?? "",
    faceCount: filters.faceCount ?? "",
    fullBody: filters.fullBody === "true",
    qualifiedSingleFullBody: filters.qualifiedSingleFullBody === "true",
    cropState: filters.cropState ?? "",
    poseCoverage: filters.poseCoverage ?? "",
    subjectSize: filters.subjectSize ?? "",
    availability: filters.availability ?? "",
    reviewDecision: filters.reviewDecision ?? "",
    qualityFinding: filters.videoQualityStatus
      ? `status:${filters.videoQualityStatus}`
      : filters.videoQualityAudioState
        ? `audio:${filters.videoQualityAudioState}`
        : Object.keys(filters).find((name) => name.startsWith("videoQuality."))?.slice(13) ?? "",
    qualityGroup: filters.videoQualityGroup ?? "",
    minConfidence: saved?.minAnalyzerConfidence ?? "",
    minWidth: saved?.minWidth ?? "",
    maxWidth: saved?.maxWidth ?? "",
    minHeight: saved?.minHeight ?? "",
    maxHeight: saved?.maxHeight ?? "",
    seed: saved?.sampleSeed ?? "",
    deduplicate: saved?.deduplicate === true,
  };
}

function CatalogCuration({ catalogId, token, sourceKind, inventoryVersion }) {
  useMediaTicket();
  const local = isLocalSource(sourceKind);
  const localVideo = sourceKind === LOCAL_VIDEO_SOURCE_KIND;
  const initialQuery = local ? LOCAL_CURATION : PRIMARY_CURATION;
  const [open, setOpen] = useState(false);
  const [query, setQuery] = useState(initialQuery);
  const [items, setItems] = useState([]);
  const [reviews, setReviews] = useState({});
  const [selectedIds, setSelectedIds] = useState(() => new Set());
  const [undoReviewToken, setUndoReviewToken] = useState(null);
  const [reviewBusy, setReviewBusy] = useState(false);
  const [facets, setFacets] = useState([]);
  const [savedViews, setSavedViews] = useState([]);
  const [projects, setProjects] = useState([]);
  const [savedName, setSavedName] = useState("");
  const [cursor, setCursor] = useState(null);
  const [total, setTotal] = useState(null);
  const [selectedRecord, setSelectedRecord] = useState(null);
  const [qualitySeek, setQualitySeek] = useState(null);
  const [rejectionReason, setRejectionReason] = useState("");
  const [busy, setBusy] = useState(false);
  const [materializing, setMaterializing] = useState(false);
  const [materialization, setMaterialization] = useState(null);
  const [materializeDraft, setMaterializeDraft] = useState({
    projectId: "",
    name: "",
    requestedCount: "20",
    seed: String(PRIMARY_CURATION.seed),
    deduplicationPolicy: "content_and_perceptual",
    includeGeneratedCaption: false,
    includeGeneratedTags: false,
    idempotencyKey: materializationKey(catalogId),
  });
  const [error, setError] = useState("");
  const abortRef = useRef(null);
  const openAbortRef = useRef(null);
  const mutationAbortRef = useRef(null);
  const materializeAbortRef = useRef(null);
  const materializeGenerationRef = useRef(0);
  const refreshedInventory = useRef(inventoryVersion);
  const runRef = useRef(null);
  const submittedQueryRef = useRef(initialQuery);

  useEffect(() => {
    const mutationController = new AbortController();
    mutationAbortRef.current = mutationController;
    return () => {
      abortRef.current?.abort();
      openAbortRef.current?.abort();
      mutationController.abort();
      materializeAbortRef.current?.abort();
      materializeGenerationRef.current += 1;
    };
  }, []);
  const selectedRecordId = selectedRecord?.id;
  const selectedRecordHash = selectedRecord?.metadata?.acquisition?.contentHash;
  useEffect(() => {
    setQualitySeek((request) => (request && request.recordId === selectedRecordId
      && request.contentHash === selectedRecordHash ? request : null));
  }, [selectedRecordId, selectedRecordHash]);
  useEffect(() => {
    const review = selectedRecordId ? reviews[selectedRecordId] : null;
    setRejectionReason(
      review?.decision === "exclude" ? (review.rejectionReason ?? "") : "",
    );
  }, [selectedRecordId, reviews]);
  // The help icon follows the inspector (a video shot or another record), then the open curation panel.
  useHelpSubView(datasetCatalogsHelp, {
    inspector: open && selectedRecord ? (localVideo && selectedRecord.metadata?.videoShot ? "shot" : "record") : null,
    panel: open ? "curation" : null,
  });
  useEffect(() => {
    abortRef.current?.abort();
    openAbortRef.current?.abort();
    materializeAbortRef.current?.abort();
    materializeGenerationRef.current += 1;
    setOpen(false);
    setItems([]);
    setSelectedRecord(null);
    setQualitySeek(null);
    setMaterialization(null);
    setMaterializing(false);
    setMaterializeDraft((current) => ({
      ...current,
      idempotencyKey: materializationKey(catalogId),
    }));
  }, [catalogId]);

  async function run(nextQuery = query, nextCursor = null, append = false, preserveReview = false) {
    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;
    setBusy(true);
    setError("");
    if (!append) submittedQueryRef.current = nextQuery;
    if (!append && !preserveReview) {
      setSelectedRecord(null);
      setSelectedIds(new Set());
    }
    const body = curationBody(nextQuery, nextCursor);
    try {
      const [page, facetPage] = await Promise.all([
        catalogsApi.catalogsItemCurationQuery(catalogId, token, {
          method: "POST",
          body: JSON.stringify(body),
          signal: controller.signal,
        }),
        nextCursor ? Promise.resolve(null) : catalogsApi.catalogsItemCurationFacets(catalogId, token, {
            method: "POST",
            body: JSON.stringify({
              query: { ...body, includeTotal: false },
              fields: local ? ["availability", "reviewDecision"] : [
                "medium",
                "personCount",
                "faceCount",
                "fullBody",
                "qualifiedSingleFullBody",
                "cropState",
                "availability",
              ],
              limitPerFacet: 12,
            }),
            signal: controller.signal,
          }),
      ]);
      if (controller.signal.aborted) return;
      setItems((current) => append ? [...current, ...(page.items ?? [])] : (page.items ?? []));
      setReviews((current) => ({
        ...(append ? current : {}),
        ...Object.fromEntries((page.reviews ?? []).map((review) => [review.recordId, review])),
      }));
      setUndoReviewToken(page.undoReviewToken ?? null);
      if (preserveReview) {
        setSelectedRecord((record) => page.items?.find((item) => item.id === record?.id) ?? null);
      }
      setCursor(page.nextCursor ?? null);
      if (!append) setTotal(page.totalCount ?? null);
      if (facetPage) setFacets(facetPage.facets ?? []);
    } catch (err) {
      if (!isAbortError(err)) setError(safeCatalogError(err, "search the catalog"));
    } finally {
      if (!controller.signal.aborted) setBusy(false);
    }
  }

  useEffect(() => {
    runRef.current = () => run(submittedQueryRef.current, null, false, true);
  });
  useEffect(() => {
    if (!inventoryVersion || inventoryVersion === refreshedInventory.current) return;
    refreshedInventory.current = inventoryVersion;
    if (open) {
      setSelectedIds(new Set());
      runRef.current?.();
    }
  }, [inventoryVersion, open]);

  async function openCuration() {
    setOpen(true);
    openAbortRef.current?.abort();
    const controller = new AbortController();
    openAbortRef.current = controller;
    try {
      const [views, projectList] = await Promise.all([
        catalogsApi.catalogsItemSavedViews(catalogId, token, { signal: controller.signal }),
        projectsApi.projects(token, { signal: controller.signal }),
      ]);
      if (controller.signal.aborted) return;
      setSavedViews(views ?? []);
      setProjects(projectList ?? []);
      setMaterializeDraft((current) => ({
        ...current,
        projectId: current.projectId || projectList?.[0]?.id || "",
      }));
    } catch {
      if (controller.signal.aborted) return;
      setSavedViews([]);
      setProjects([]);
    }
    if (!controller.signal.aborted) await run(local ? query : PRIMARY_CURATION);
  }

  async function saveView(event) {
    const signal = mutationAbortRef.current.signal;
    event.preventDefault();
    if (!savedName.trim()) return;
    try {
      const saved = await catalogsApi.catalogsItemSavedViews(catalogId, token, {
          method: "POST",
          body: JSON.stringify({ name: savedName.trim(), query: curationBody(query) }),
          signal,
        },
      );
      if (signal.aborted) return;
      setSavedViews((current) => [...current, saved]);
      setSavedName("");
    } catch (err) {
      if (!signal.aborted) setError(safeCatalogError(err, "save the catalog view"));
    }
  }

  const reviewable = (record) => record?.metadata?.acquisition?.availability === "available"
    && Boolean(record.metadata.acquisition.contentHash);

  async function setReview(record, decision) {
    if (reviewBusy || (local && !reviewable(record))) return;
    const recordId = record.id;
    const signal = mutationAbortRef.current.signal;
    setReviewBusy(true);
    try {
      const review = await catalogsApi.catalogsItemRecordsItemReview(catalogId, recordId, token, {
        method: "PUT",
        body: JSON.stringify({
          decision,
          rejectionReason: decision === "exclude" ? rejectionReason.trim() : null,
          expectedContentHash: local ? record.metadata.acquisition.contentHash : undefined,
        }),
        signal,
      });
      if (signal.aborted) return;
      setReviews((current) => {
        const next = { ...current };
        if (review) next[recordId] = review;
        else delete next[recordId];
        return next;
      });
      setRejectionReason("");
      if (local && (submittedQueryRef.current.reviewDecision || undoReviewToken)) {
        setSelectedIds(new Set());
        await runRef.current?.();
      }
    } catch (err) {
      if (!signal.aborted) setError(safeCatalogError(err, "save the record review"));
    } finally {
      if (!signal.aborted) setReviewBusy(false);
    }
  }

  async function editVideoShot(record, operation) {
    const signal = mutationAbortRef.current.signal;
    if (reviewBusy || !reviewable(record)) return;
    setReviewBusy(true);
    setError("");
    try {
      const result = await catalogsApi.catalogsItemVideoShots(catalogId, token, {
        method: "POST",
        body: JSON.stringify({
          recordId: record.id,
          expectedContentHash: record.metadata.acquisition.contentHash,
          ...operation,
        }),
        signal,
      });
      if (signal.aborted) return;
      setSelectedIds(new Set());
      await runRef.current?.();
      if (!signal.aborted) setSelectedRecord(result.item);
    } catch (err) {
      if (!signal.aborted) setError(safeCatalogError(err, "edit the video shot"));
    } finally {
      if (!signal.aborted) setReviewBusy(false);
    }
  }

  async function submitBulkReview(decision) {
    const signal = mutationAbortRef.current.signal;
    const records = items.filter((record) => selectedIds.has(record.id) && reviewable(record))
      .map((record) => ({ recordId: record.id, expectedContentHash: record.metadata.acquisition.contentHash }));
    if (reviewBusy || (decision === null ? !undoReviewToken : !records.length)) return;
    setReviewBusy(true);
    try {
      const result = decision === null
        ? await catalogsApi.catalogsItemUndoReview(catalogId, token, {
          method: "POST",
          body: JSON.stringify({ expectedToken: undoReviewToken }),
          signal,
        })
        : await catalogsApi.catalogsItemBulkReview(catalogId, token, {
          method: "POST",
          body: JSON.stringify({ decision, records }),
          signal,
        });
      if (signal.aborted) return;
      setUndoReviewToken(result.undoToken ?? null);
      setSelectedIds(new Set());
      setReviews((current) => {
        const next = { ...current };
        for (const recordId of result.recordIds) delete next[recordId];
        for (const review of result.reviews) next[review.recordId] = review;
        return next;
      });
      if (submittedQueryRef.current.reviewDecision) await runRef.current?.();
    } catch (err) {
      if (!signal.aborted) setError(safeCatalogError(err, "update the selected reviews"));
    } finally {
      if (!signal.aborted) setReviewBusy(false);
    }
  }

  function toggleReviewSelection(recordId, checked) {
    setSelectedIds((current) => {
      const next = new Set(current);
      if (checked && next.size < 100) next.add(recordId);
      else if (!checked) next.delete(recordId);
      return next;
    });
  }

  function handleReviewKey(event, record) {
    if (!local || event.altKey || event.ctrlKey || event.metaKey || event.repeat) return;
    const action = REVIEW_KEYS[event.key.toLowerCase()];
    if (!action) return;
    event.preventDefault();
    void setReview(record, action);
  }

  async function materializeResults(event) {
    event.preventDefault();
    const seed = Number(materializeDraft.seed);
    if (!Number.isSafeInteger(seed) || seed < 0 || seed > MAX_SAFE_INTEGER_SEED) {
      setError(`Sampling seed must be a whole number between 0 and ${MAX_SAFE_INTEGER_SEED}.`);
      return;
    }
    materializeAbortRef.current?.abort();
    const controller = new AbortController();
    materializeAbortRef.current = controller;
    const generation = materializeGenerationRef.current + 1;
    materializeGenerationRef.current = generation;
    setMaterializing(true);
    setMaterialization(null);
    setError("");
    try {
      const result = await catalogsApi.catalogsItemMaterialize(catalogId, token, {
          method: "POST",
          body: JSON.stringify({
            ...materializeDraft,
            requestedCount: Number(materializeDraft.requestedCount),
            seed,
            query: curationBody(query),
            idempotencyKey: materializeDraft.idempotencyKey,
          }),
          signal: controller.signal,
        });
      if (controller.signal.aborted || materializeGenerationRef.current !== generation) return;
      setMaterialization(result);
      setMaterializeDraft((current) => ({
        ...current,
        idempotencyKey: materializationKey(catalogId),
      }));
    } catch (err) {
      if (
        !controller.signal.aborted
        && materializeGenerationRef.current === generation
        && !isAbortError(err)
      ) {
        setError(err?.message || safeCatalogError(err, "create the training dataset"));
      }
    } finally {
      if (!controller.signal.aborted && materializeGenerationRef.current === generation) {
        setMaterializing(false);
      }
    }
  }

  if (!open) {
    return (
      <section className="catalog-detail-section catalog-curation-intro">
        <div>
          <h3>Curate records</h3>
          <p className="muted">{local
            ? (localVideo ? "Review and edit shots without changing the source videos." : "Review images in place. Keep or reject them without changing the source files.")
            : "Search analyzed records, review thumbnails, and reproduce seeded samples without loading the catalog into the browser."}</p>
        </div>
        <button className="primary-action" onClick={openCuration} type="button">Browse catalog</button>
      </section>
    );
  }

  return (
    <section className="catalog-detail-section catalog-curation" aria-labelledby="catalog-curation-title">
      <div className="catalog-section-heading">
        <div>
          <h3 id="catalog-curation-title">Catalog curation</h3>
          <p className="muted">{total === null ? `${items.length} loaded` : `${count(total)} matches`}</p>
        </div>
        <button className="secondary-action" onClick={() => setOpen(false)} type="button">Close</button>
      </div>
      <form
        className="catalog-curation-filters"
        onSubmit={(event) => {
          event.preventDefault();
          run(query);
        }}
      >
        {local ? <>
          <label className="settings-field">
            <span>Review decision</span>
            <select value={query.reviewDecision} onChange={(event) => {
              const next = { ...query, reviewDecision: event.target.value };
              setQuery(next);
              run(next);
            }}>
              <option value="">All decisions</option><option value="include">Kept</option>
              <option value="exclude">Rejected</option><option value="default">Undecided</option>
            </select>
          </label>
          <label className="settings-field">
            <span>Availability</span>
            <select value={query.availability} onChange={(event) => {
              const next = { ...query, availability: event.target.value };
              setQuery(next);
              run(next);
            }}>
              <option value="">All files</option><option value="available">Available</option>
              <option value="missing">Missing</option><option value="unreadable">Unreadable</option>
            </select>
          </label>
          {localVideo ? (
            <CatalogVideoQualityFilter value={query.qualityFinding} onChange={(qualityFinding) => {
              const next = { ...query, qualityFinding };
              setQuery(next);
              run(next);
            }} />
          ) : null}
          {localVideo && query.qualityGroup ? (
            <button className="secondary-action" onClick={() => {
              const next = { ...query, qualityGroup: "" };
              setQuery(next);
              run(next);
            }} type="button">Clear similar takes filter</button>
          ) : null}
        </> : <>
        <label className="settings-field catalog-curation-search">
          <span>Caption or generated tag</span>
          <input
            aria-label="Catalog text search"
            onChange={(event) => setQuery((current) => ({ ...current, text: event.target.value }))}
            placeholder="red dress, full_body…"
            value={query.text}
          />
        </label>
        {[
          ["medium", "Medium", ["", "photograph", "illustration", "render"]],
          ["personCount", "People", ["", "0", "1", "2"]],
          ["faceCount", "Faces", ["", "0", "1", "2"]],
          ["cropState", "Crop", ["", "uncropped", "cropped", "unknown"]],
          ["availability", "Availability", ["", "available", "shared", "discarded", "unknown"]],
        ].map(([field, label, values]) => (
          <label className="settings-field" key={field}>
            <span>{label}</span>
            <select
              aria-label={label}
              onChange={(event) => setQuery((current) => ({ ...current, [field]: event.target.value }))}
              value={query[field]}
            >
              {values.map((value) => <option key={value || "any"} value={value}>{value || "Any"}</option>)}
            </select>
          </label>
        ))}
        {[
          ["poseCoverage", "Pose coverage", "0.01"],
          ["subjectSize", "Subject size", "0.01"],
          ["minConfidence", "Min confidence", "0.01"],
          ["minWidth", "Min width", "1"],
          ["maxWidth", "Max width", "1"],
          ["minHeight", "Min height", "1"],
          ["maxHeight", "Max height", "1"],
          ["seed", "Sample seed", "1"],
        ].map(([field, label, step]) => (
          <label className="settings-field" key={field}>
            <span>{label}</span>
            <input
              aria-label={label}
              min="0"
              onChange={(event) => setQuery((current) => ({ ...current, [field]: event.target.value }))}
              step={step}
              type="number"
              value={query[field]}
            />
          </label>
        ))}
        <label className="catalog-curation-check"><input checked={query.fullBody} onChange={(event) => setQuery((current) => ({ ...current, fullBody: event.target.checked }))} type="checkbox" /> Full body visible</label>
        <label className="catalog-curation-check"><input checked={query.qualifiedSingleFullBody} onChange={(event) => setQuery((current) => ({ ...current, qualifiedSingleFullBody: event.target.checked }))} type="checkbox" /> Qualified single full body</label>
        <label className="catalog-curation-check"><input checked={query.deduplicate} onChange={(event) => setQuery((current) => ({ ...current, deduplicate: event.target.checked }))} type="checkbox" /> Deduplicate content and perceptual matches</label>
        <div className="catalog-curation-filter-actions">
          <button className="primary-action" disabled={busy} type="submit">Apply filters</button>
          <button className="secondary-action" onClick={() => { setQuery(PRIMARY_CURATION); run(PRIMARY_CURATION); }} type="button">Photo + one qualified full body</button>
        </div>
        </>}
      </form>
      {error ? <p className="notice error" role="alert">{error}</p> : null}
      {localVideo ? (
        <CatalogVideoQualityControls key={`shot-quality:${catalogId}`} catalogId={catalogId} token={token}
          onComplete={() => runRef.current?.()} />
      ) : null}
      <div className="catalog-facets" aria-label="Faceted counts">
        {facets.map((facet) => (
          <span key={facet.field}><strong>{facet.field}</strong>{facet.values?.map((value) => `${value.value} (${count(value.count)})`).join(" · ")}</span>
        ))}
      </div>
      <form className="catalog-saved-view-form" onSubmit={saveView}>
        <label className="settings-field"><span>Save current view</span><input onChange={(event) => setSavedName(event.target.value)} placeholder="Full-body photos" value={savedName} /></label>
        <button className="secondary-action strong" disabled={!savedName.trim()} type="submit">Save view</button>
        <select
          aria-label="Saved catalog views"
          onChange={(event) => {
            const saved = savedViews.find((view) => view.id === event.target.value);
            if (saved) {
              const next = curationFromSaved(saved.query);
              setQuery(next);
              run(next);
            }
          }}
          value=""
        >
          <option value="">Saved views ({savedViews.length})</option>
          {savedViews.map((view) => <option key={view.id} value={view.id}>{view.name}</option>)}
        </select>
      </form>
      {sourceKind === LOCAL_IMAGE_SOURCE_KIND ? (
        <CatalogImageShortlist key={catalogId} catalogId={catalogId} token={token} projects={projects} />
      ) : null}
      {localVideo ? <CatalogVideoDataset key={`video-dataset:${catalogId}`} catalogId={catalogId} token={token} projects={projects} /> : null}
      {!local ? <form className="catalog-materialize-form" noValidate onSubmit={materializeResults}>
        <div className="catalog-section-heading">
          <div>
            <h4>Create training dataset from results</h4>
            <p className="muted">SceneWorks copies verified image bytes and provenance into the project. The dataset will not depend on this catalog afterward.</p>
          </div>
        </div>
        <label className="settings-field">
          <span>Project</span>
          <select
            aria-label="Training dataset project"
            onChange={(event) => setMaterializeDraft((current) => ({ ...current, projectId: event.target.value }))}
            required
            value={materializeDraft.projectId}
          >
            {!projects.length ? <option value="">No projects available</option> : null}
            {projects.map((project) => <option key={project.id} value={project.id}>{project.name}</option>)}
          </select>
        </label>
        <label className="settings-field">
          <span>Dataset name</span>
          <input
            aria-label="Training dataset name"
            maxLength="120"
            onChange={(event) => setMaterializeDraft((current) => ({ ...current, name: event.target.value }))}
            placeholder="Curated full-body photos"
            required
            value={materializeDraft.name}
          />
        </label>
        <label className="settings-field">
          <span>Result count</span>
          <input
            aria-label="Training dataset result count"
            max="500"
            min="1"
            onChange={(event) => setMaterializeDraft((current) => ({ ...current, requestedCount: event.target.value }))}
            required
            type="number"
            value={materializeDraft.requestedCount}
          />
        </label>
        <label className="settings-field">
          <span>Sampling seed</span>
          <input
            aria-label="Training dataset sampling seed"
            max={MAX_SAFE_INTEGER_SEED}
            min="0"
            onChange={(event) => setMaterializeDraft((current) => ({ ...current, seed: event.target.value }))}
            required
            type="number"
            value={materializeDraft.seed}
          />
        </label>
        <label className="settings-field">
          <span>Deduplication policy</span>
          <select
            aria-label="Training dataset deduplication policy"
            onChange={(event) => setMaterializeDraft((current) => ({ ...current, deduplicationPolicy: event.target.value }))}
            value={materializeDraft.deduplicationPolicy}
          >
            <option value="content_and_perceptual">Content + perceptual matches</option>
            <option value="none">No deduplication</option>
          </select>
        </label>
        <label className="catalog-curation-check">
          <input
            checked={materializeDraft.includeGeneratedCaption}
            onChange={(event) => setMaterializeDraft((current) => ({ ...current, includeGeneratedCaption: event.target.checked }))}
            type="checkbox"
          />
          Append generated captions when available
        </label>
        <label className="catalog-curation-check">
          <input
            checked={materializeDraft.includeGeneratedTags}
            onChange={(event) => setMaterializeDraft((current) => ({ ...current, includeGeneratedTags: event.target.checked }))}
            type="checkbox"
          />
          Append generated tags when available
        </label>
        <button
          className="primary-action"
          disabled={materializing || !materializeDraft.projectId || !materializeDraft.name.trim()}
          type="submit"
        >
          {materializing ? "Verifying and copying results…" : "Create training dataset"}
        </button>
        {materializing ? <p className="muted" role="status">Selecting deterministic replacements and copying verified images into project storage…</p> : null}
        {materialization ? (
          <p className="notice success" role="status">
            Created {materialization.dataset?.name} with {count(materialization.materializedCount)} images.
            {materialization.skipped?.length ? ` ${count(materialization.skipped.length)} unavailable or duplicate candidates were replaced.` : ""}
          </p>
        ) : null}
      </form> : null}
      {local ? (
        <div className="catalog-record-review-actions">
          <span>{count(selectedIds.size)} selected</span>
          {REVIEW_DECISIONS.map(([decision, label]) => (
            <button className="secondary-action" disabled={!selectedIds.size || reviewBusy} key={decision}
              onClick={() => submitBulkReview(decision)} type="button">{label} selected</button>
          ))}
          <button className="secondary-action" disabled={!undoReviewToken || reviewBusy}
            onClick={() => submitBulkReview(null)} type="button">Undo last bulk decision</button>
          <span className="field-hint">With a thumbnail focused, K keeps, R rejects, and U clears the decision.</span>
        </div>
      ) : null}
      <div className="catalog-thumbnail-grid" aria-label="Catalog thumbnails">
        {items.map((record) => {
          const review = reviews[record.id];
          const label = record.metadata?.localSource?.relativePath ?? record.metadata?.caption ?? record.id;
          const availability = record.metadata?.acquisition?.availability;
          const shot = localVideo ? record.metadata?.videoShot : null;
          const decisionLabel = review?.decision === "include" ? "Kept" : review?.decision === "exclude" ? "Rejected" : "Undecided";
          const tile = (
            <button className={`catalog-thumbnail-card catalog-thumbnail-card--${review?.decision ?? "default"}`}
              key={record.id} onClick={() => { setSelectedRecord(record); setQualitySeek(null); }}
              onKeyDown={(event) => handleReviewKey(event, record)} type="button">
              {(!local || record.thumbnailPath) && (
                <img alt={label} key={local ? record.metadata?.acquisition?.contentHash : record.id}
                  loading="lazy" src={catalogThumbnailUrl(catalogId, record.id)} />
              )}
              <span title={label}>{label}</span>
              {shot ? <small>{formatCatalogVideoTime(shot.startUs)}–{formatCatalogVideoTime(shot.endUs)}</small> : null}
              <small>{local ? `${decisionLabel}${availability === "available" ? "" : ` · ${availability}`}`
                : `${record.metadata?.analysis?.medium ?? record.metadata?.medium ?? "Unclassified"}${review ? ` · ${review.decision}` : ""}`}</small>
            </button>
          );
          if (!local) return tile;
          return (
            <div className="catalog-review-tile" key={record.id}>
              {tile}
              <label>
                <input aria-label={`Select ${label}`} checked={selectedIds.has(record.id)}
                  disabled={!reviewable(record) || reviewBusy || (selectedIds.size >= 100 && !selectedIds.has(record.id))}
                  onChange={(event) => toggleReviewSelection(record.id, event.target.checked)} type="checkbox" />
                Select
              </label>
            </div>
          );
        })}
      </div>
      {!items.length && !busy ? <p className="muted">No records match this view. <HelpLink topic="dataset-catalogs" anchor="catalog-curation" /></p> : null}
      {cursor ? <button className="secondary-action catalog-load-more" disabled={busy} onClick={() => run(query, cursor, true)} type="button">Load next page</button> : null}
      {selectedRecord ? (
        <aside className="catalog-record-inspector">
          <div className="catalog-section-heading"><h4>Inspect record</h4><button onClick={() => setSelectedRecord(null)} type="button">Close</button></div>
          <strong>{selectedRecord.metadata?.localSource?.relativePath ?? selectedRecord.id}</strong>
          {localVideo && selectedRecord.metadata?.acquisition?.message ? (
            <p className="muted">{selectedRecord.metadata.acquisition.message}</p>
          ) : null}
          {localVideo && reviewable(selectedRecord) && selectedRecord.metadata?.videoShot ? (
            <CatalogVideoShotEditor
              catalogId={catalogId}
              disabled={reviewBusy}
              key={`${selectedRecord.id}:${selectedRecord.metadata.acquisition.contentHash}`}
              onEdit={(operation) => editVideoShot(selectedRecord, operation)}
              record={selectedRecord}
              seekRequest={qualitySeek?.recordId === selectedRecordId
                && qualitySeek.contentHash === selectedRecordHash ? qualitySeek : null}
              onSeekHandled={(handled) => setQualitySeek((request) => request === handled ? null : request)}
            />
          ) : null}
          {localVideo ? (
            <CatalogVideoQualityDetails record={selectedRecord}
              onGroup={(qualityGroup) => {
                const next = { ...query, qualityFinding: "", qualityGroup };
                setQuery(next);
                run(next);
              }}
              onPreview={(microseconds) => setQualitySeek({
                recordId: selectedRecordId, contentHash: selectedRecordHash, microseconds,
              })}
            />
          ) : null}
          {localVideo && reviewable(selectedRecord) && selectedRecord.metadata?.videoShot ? (
            <CatalogVideoCaption catalogId={catalogId} record={selectedRecord} token={token}
              key={`caption:${selectedRecord.id}:${selectedRecord.metadata.acquisition.contentHash}`} />
          ) : null}
          {(!local || selectedRecord.metadata?.caption) ? <p>{selectedRecord.metadata?.caption ?? "No original caption"}</p> : null}
          {!local ? <code>{JSON.stringify(selectedRecord.metadata?.analysis ?? {}, null, 2)}</code> : null}
          <div className="catalog-record-review-actions">
            {local ? REVIEW_DECISIONS.map(([decision, label]) => (
              <button className="secondary-action" disabled={!reviewable(selectedRecord) || reviewBusy}
                key={decision} onClick={() => setReview(selectedRecord, decision)} type="button">{label}</button>
            )) : <>
              <button className="secondary-action" disabled={reviewBusy} onClick={() => setReview(selectedRecord, "include")} type="button">Include</button>
              <input aria-label="Rejection reason" onChange={(event) => setRejectionReason(event.target.value)} placeholder="Rejection reason" value={rejectionReason} />
              <button className="danger-action" disabled={!rejectionReason.trim() || reviewBusy} onClick={() => setReview(selectedRecord, "exclude")} type="button">Exclude</button>
              <button className="secondary-action" disabled={reviewBusy} onClick={() => setReview(selectedRecord, "default")} type="button">Clear override</button>
            </>}
          </div>
        </aside>
      ) : null}
    </section>
  );
}

export function DatasetCatalogsScreen() {
  // useAppStatic, NOT useAppContext: this screen polls its own catalog list and must not also
  // re-render on every SSE job tick (sc-8855). That is why the required-model notice below is
  // given no `downloadJobs` — it falls back to its local "Queued" state, which needs no live jobs.
  const { token = "", models = [], createModelDownloadJob, setActiveView } = useAppStatic();
  const screenActive = useScreenActive();
  // The two cache-only preprocessors structured analysis resolves before it can run
  // (catalog_semantic_jobs.rs). Declaration order is display order.
  const missingStructuredModels = useMemo(
    () => missingRequiredModels(models, [PERSON_DETECT_MODEL_ID, POSE_DETECT_MODEL_ID]),
    [models],
  );
  const [catalogs, setCatalogs] = useState([]);
  const [selectedId, setSelectedId] = useState("");
  const [loading, setLoading] = useState(true);
  const [busy, setBusy] = useState("");
  const [pollEpoch, setPollEpoch] = useState(0);
  const [error, setError] = useState("");
  const [createDraft, setCreateDraft] = useState(EMPTY_CREATE);
  const [attachPath, setAttachPath] = useState("");
  const [analyzerDraft, setAnalyzerDraft] = useState(DEFAULT_ANALYZER_SETTINGS);
  const [analysisGpu, setAnalysisGpu] = useState("auto");
  const generationRef = useRef(0);
  // Poll invalidation and mutation ownership are intentionally independent. A hidden
  // keep-alive screen tears down its poller, but that must not strand an owned mutation's
  // busy state when the screen becomes active again.
  const mutationGenerationRef = useRef(0);
  const analyzerDraftVersionRef = useRef("");
  const pollAbortRef = useRef(null);
  const mutationAbortRef = useRef(null);
  const selected = catalogs.find((catalog) => catalog.id === selectedId) ?? null;
  // Status changes only while a processor is actively making progress. A terminal or
  // paused catalog has no useful periodic work, and a kept-alive screen must not keep
  // its poller alive behind another route.
  const shouldPollSelected = screenActive && selected?.processing?.state === "running";

  useEffect(() => {
    const version = selected
      ? `${selected.id}:${selected.analyzerConfig?.revision ?? 0}`
      : "";
    if (analyzerDraftVersionRef.current === version) return;
    analyzerDraftVersionRef.current = version;
    setAnalyzerDraft(analyzerSettings(selected?.analyzerConfig?.settings));
  }, [selected]);

  const persistSelection = useCallback((id) => {
    generationRef.current += 1;
    pollAbortRef.current?.abort();
    mutationAbortRef.current?.abort();
    mutationGenerationRef.current += 1;
    setBusy("");
    setSelectedId(id);
    persistNavigationPreferences({ selectedCatalogId: id });
  }, []);

  const refresh = useCallback(async ({ quiet = false, signal, generation = generationRef.current } = {}) => {
    if (!quiet) setLoading(true);
    try {
      const next = await catalogsApi.catalogs(token, { signal });
      if (signal?.aborted || generation !== generationRef.current) return next;
      setCatalogs(Array.isArray(next) ? next : []);
      setSelectedId((current) => {
        if (next.some((catalog) => catalog.id === current)) return current;
        return next[0]?.id ?? "";
      });
      setError("");
      return next;
    } catch (err) {
      if (!isAbortError(err) && generation === generationRef.current) {
        setError(safeCatalogError(err, "load catalogs"));
      }
      return [];
    } finally {
      if (!quiet && !signal?.aborted && generation === generationRef.current) setLoading(false);
    }
  }, [token]);

  useEffect(() => {
    const generation = ++generationRef.current;
    const controller = new AbortController();
    Promise.all([
      systemApi.uiPreferences(token, { signal: controller.signal }).catch(() => ({})),
      refresh({ signal: controller.signal, generation }),
    ]).then(([preferences, next]) => {
      if (controller.signal.aborted || generation !== generationRef.current) return;
      const preferred = preferences?.selectedCatalogId;
      if (preferred && next.some((catalog) => catalog.id === preferred)) setSelectedId(preferred);
    });
    return () => {
      generationRef.current += 1;
      controller.abort();
      pollAbortRef.current?.abort();
      mutationAbortRef.current?.abort();
      mutationGenerationRef.current += 1;
    };
  }, [refresh, token]);

  useEffect(() => {
    if (!selectedId || !shouldPollSelected) return undefined;
    const generation = ++generationRef.current;
    let timer = null;
    let stopped = false;
    const poll = async () => {
      const controller = new AbortController();
      pollAbortRef.current?.abort();
      pollAbortRef.current = controller;
      try {
        const updated = await catalogsApi.catalogsItemStatus(selectedId, token, { signal: controller.signal });
        if (stopped || controller.signal.aborted || generation !== generationRef.current) return;
        setCatalogs((current) => current.map((catalog) => (
          catalog.id === updated.id
            ? { ...catalog, ...updated, storage: updated.storage ?? catalog.storage }
            : catalog
        )));
        setError("");
        // Do not arm another timer after the response itself reaches a terminal or
        // paused state. The render triggered above will also tear this effect down,
        // but this closes the small interval before that cleanup runs.
        if (updated.processing?.state !== "running") stopped = true;
      } catch (err) {
        if (isAbortError(err) || stopped || generation !== generationRef.current) return;
        if (err.status === 404) {
          setError("That catalog is no longer attached. The catalog list was refreshed.");
          await refresh({ quiet: true, generation });
        } else {
          setError(safeCatalogError(err, "refresh catalog status"));
        }
      } finally {
        if (!stopped && generation === generationRef.current) {
          timer = window.setTimeout(poll, 3000);
        }
      }
    };
    timer = window.setTimeout(poll, 3000);
    return () => {
      stopped = true;
      generationRef.current += 1;
      if (timer !== null) window.clearTimeout(timer);
      pollAbortRef.current?.abort();
    };
  }, [pollEpoch, refresh, selectedId, shouldPollSelected, token]);

  async function chooseFolder(setter) {
    if (!isDesktop) return;
    try {
      const chosen = await tauriInvoke("choose_folder");
      if (chosen) setter(chosen);
    } catch (err) {
      setError(safeCatalogError(err, "open the folder picker"));
    }
  }

  async function mutate(action, request, success) {
    const mutationGeneration = ++mutationGenerationRef.current;
    pollAbortRef.current?.abort();
    mutationAbortRef.current?.abort();
    const controller = new AbortController();
    mutationAbortRef.current = controller;
    setBusy(action);
    setError("");
    try {
      const result = await request(controller.signal);
      if (controller.signal.aborted || mutationGeneration !== mutationGenerationRef.current) return;
      const next = await refresh({ quiet: true, signal: controller.signal });
      if (controller.signal.aborted || mutationGeneration !== mutationGenerationRef.current) return;
      success?.(result, next);
    } catch (err) {
      if (!isAbortError(err) && mutationGeneration === mutationGenerationRef.current) {
        setError(safeCatalogError(err, action));
      }
    } finally {
      if (mutationGeneration === mutationGenerationRef.current) {
        setBusy("");
        setPollEpoch((current) => current + 1);
      }
    }
  }

  async function createCatalog(event) {
    event.preventDefault();
    const body = {
      name: createDraft.name.trim(),
      path: createDraft.path.trim(),
    };
    if (createDraft.sourcePath.trim()) {
      body.sourceConfig = {
        kind: createDraft.sourceKind,
        paths: [createDraft.sourcePath.trim()],
        options: {},
      };
    }
    await mutate(
      "create the catalog",
      (signal) => catalogsApi.catalogs(token, {
        method: "POST",
        body: JSON.stringify(body),
        signal,
      }),
      (created) => {
        setCreateDraft(EMPTY_CREATE);
        persistSelection(created.id);
      },
    );
  }

  async function attachCatalog(event) {
    event.preventDefault();
    await mutate(
      "attach the catalog",
      (signal) => catalogsApi.catalogsAttach(token, {
        method: "POST",
        body: JSON.stringify({ path: attachPath.trim() }),
        signal,
      }),
      (attached) => {
        setAttachPath("");
        persistSelection(attached.id);
      },
    );
  }

  async function changeProcessing(action) {
    if (!selected) return;
    await mutate(
      `${action} processing`,
      (signal) => catalogsApi.catalogsItemItem (selected.id, action, token, {
        method: "POST",
        body: JSON.stringify({
          expectedRevision: selected.processingControl?.revision ?? 0,
        }),
        signal,
      }),
      (updated) => setCatalogs((current) => current.map((item) => item.id === updated.id ? updated : item)),
    );
  }

  async function saveAnalyzerConfig(event) {
    event.preventDefault();
    if (!selected) return;
    await mutate(
      "save analyzer settings",
      (signal) => catalogsApi.catalogsItemAnalyzerConfig(selected.id, token, {
          method: "PUT",
          body: JSON.stringify({
            expectedRevision: selected.analyzerConfig?.revision ?? 0,
            settings: analyzerDraft,
          }),
          signal,
        }),
      (updated) => setCatalogs((current) =>
        current.map((item) => item.id === updated.id ? updated : item)),
    );
  }

  async function runAnalysis() {
    if (!selected) return;
    await mutate(
      "start catalog analysis",
      (signal) => catalogsApi.catalogsItemAnalyze(selected.id, token, {
          method: "POST",
          body: JSON.stringify({
            expectedAnalyzerConfigRevision: selected.analyzerConfig?.revision ?? 0,
            requestedGpu: analysisGpu.trim() || "auto",
            batchSize: 16,
          }),
          signal,
        }),
    );
  }

  async function detach() {
    if (!selected || !(await appConfirm({
      title: "Detach catalog?",
      message: `"${selected.name}" will disappear from SceneWorks, but every catalog file will remain on disk.`,
      confirmLabel: "Detach catalog",
    }))) return;
    await mutate(
      "detach the catalog",
      (signal) => catalogsApi.catalogsItem (selected.id, token, {
        method: "DELETE",
        signal,
      }),
      (_detached, next) => persistSelection(next[0]?.id ?? ""),
    );
  }

  async function deleteOnDisk() {
    if (!selected || !(await appConfirm({
      title: "Delete catalog files?",
      message: `Permanently delete "${selected.name}" and its database, manifest, and generated artifacts from disk? Source images are not part of the catalog and are not deleted. This cannot be undone.`,
      confirmLabel: "Delete files permanently",
      tone: "danger",
    }))) return;
    await mutate(
      "delete the catalog files",
      (signal) => catalogsApi.catalogsItemOnDisk(selected.id, token, {
        method: "DELETE",
        signal,
      }),
      (_deleted, next) => persistSelection(next[0]?.id ?? ""),
    );
  }

  const analyzerEntries = useMemo(() => Object.entries(selected?.analyzerVersions ?? {}), [selected]);
  const selectedIsLocal = isLocalSource(selected?.sourceConfig?.kind);
  const selectedSourceIsSchedulable = (selected?.sourceConfig?.kind === "parquet" || selectedIsLocal)
    && selected.sourceConfig.paths?.length === 1;

  return (
    <div className="dataset-catalogs-screen">
      <section className="work-panel catalog-create-panel">
        <div className="work-panel-rule" />
        <div className="work-panel-head">
          <div className="work-panel-head-text">
            <span className="work-panel-eyebrow">Global data library</span>
            <h2>Create or attach a catalog</h2>
            <p className="work-panel-hint">Catalogs live outside projects and can index very large datasets in place.</p>
          </div>
          <button className="secondary-action" disabled={loading} onClick={() => refresh()} type="button">
            <Icon.Refresh /> Refresh
          </button>
        </div>
        <div className="catalog-forms">
          <form aria-label="Create catalog" onSubmit={createCatalog}>
            <h3>New catalog</h3>
            <label className="settings-field">
              <span>Name</span>
              <input
                onChange={(event) => setCreateDraft((draft) => ({ ...draft, name: event.target.value }))}
                placeholder="Product photography"
                required
                value={createDraft.name}
              />
            </label>
            <label className="settings-field">
              <span>Catalog folder</span>
              <span className="catalog-path-input">
                <input
                  aria-label="Catalog folder"
                  onChange={(event) => setCreateDraft((draft) => ({ ...draft, path: event.target.value }))}
                  placeholder="Absolute folder path"
                  required
                  value={createDraft.path}
                />
                {isDesktop ? (
                  <button aria-label="Choose catalog folder" onClick={() => chooseFolder((path) => setCreateDraft((draft) => ({ ...draft, path })))} type="button">
                    <Icon.Folder />
                  </button>
                ) : null}
              </span>
            </label>
            <label className="settings-field">
              <span>Source type</span>
              <select
                aria-describedby="catalog-source-support"
                onChange={(event) => setCreateDraft((draft) => ({ ...draft, sourceKind: event.target.value }))}
                value={createDraft.sourceKind}
              >
                <option value="parquet">Parquet dataset folder</option>
                <option value={LOCAL_IMAGE_SOURCE_KIND}>Local images (read-only)</option>
                <option value={LOCAL_VIDEO_SOURCE_KIND}>Local videos (read-only)</option>
              </select>
              <small className="muted" id="catalog-source-support">Local folders include subfolders. Images support JPEG, PNG, and WebP. Videos support MP4, MOV, and WebM.</small>
            </label>
            <label className="settings-field">
              <span>Source folder {!isLocalSource(createDraft.sourceKind) ? <small>(optional)</small> : null}</span>
              <span className="catalog-path-input">
                <input
                  aria-label="Source folder"
                  required={isLocalSource(createDraft.sourceKind)}
                  onChange={(event) => setCreateDraft((draft) => ({ ...draft, sourcePath: event.target.value }))}
                  placeholder="Absolute source path"
                  value={createDraft.sourcePath}
                />
                {isDesktop ? (
                  <button aria-label="Choose source folder" onClick={() => chooseFolder((path) => setCreateDraft((draft) => ({ ...draft, sourcePath: path })))} type="button">
                    <Icon.Folder />
                  </button>
                ) : null}
              </span>
            </label>
            <button className="primary-action" disabled={Boolean(busy) || !createDraft.name.trim() || !createDraft.path.trim()} type="submit">
              Create catalog
            </button>
          </form>
          <form aria-label="Attach catalog" onSubmit={attachCatalog}>
            <h3>Existing catalog</h3>
            <p className="muted">Attach a SceneWorks catalog folder without moving or copying it.</p>
            <label className="settings-field">
              <span>Catalog folder</span>
              <span className="catalog-path-input">
                <input
                  aria-label="Existing catalog folder"
                  onChange={(event) => setAttachPath(event.target.value)}
                  placeholder="Absolute folder path"
                  required
                  value={attachPath}
                />
                {isDesktop ? (
                  <button aria-label="Choose existing catalog folder" onClick={() => chooseFolder(setAttachPath)} type="button">
                    <Icon.Folder />
                  </button>
                ) : null}
              </span>
            </label>
            <button className="secondary-action strong" disabled={Boolean(busy) || !attachPath.trim()} type="submit">
              Attach catalog
            </button>
          </form>
        </div>
      </section>

      {error ? <p className="notice error" role="alert">{error}</p> : null}

      <section className="catalog-workspace">
        <div className="catalog-list" aria-label="Dataset catalogs">
          <div className="catalog-list-heading">
            <h2>Catalogs</h2>
            <span>{catalogs.length}</span>
          </div>
          {loading ? <p className="muted">Loading catalogs…</p> : null}
          {!loading && catalogs.length === 0 ? (
            <div className="empty-state">
              <Icon.Folder size={28} />
              <h3>No catalogs attached</h3>
              <p>Create one above. No workspace or training dataset is required.</p>
              <HelpLink topic="dataset-catalogs" anchor="create-or-attach-a-catalog" />
            </div>
          ) : null}
          {catalogs.map((catalog) => (
            <CatalogListItem
              catalog={catalog}
              key={catalog.id}
              onSelect={persistSelection}
              selected={catalog.id === selectedId}
            />
          ))}
        </div>

        <div className="catalog-detail">
          {!selected ? (
            <div className="empty-state">
              <h3>Select a catalog</h3>
              <p>Choose a catalog to inspect its source, analyzers, progress, and storage.</p>
              <HelpLink topic="dataset-catalogs" anchor="catalogs-list" />
            </div>
          ) : (
            <>
              <header className="catalog-detail-header">
                <div>
                  <span className="work-panel-eyebrow">Dataset catalog</span>
                  <h2>{selected.name}</h2>
                  <p className="catalog-path" title={String(selected.path)}>{String(selected.path)}</p>
                </div>
                <div className="catalog-detail-actions">
                  {selected.processing?.state === "running" ? (
                    <button
                      className="secondary-action"
                      disabled={Boolean(busy) || selected.processingControl?.desiredState === "paused"}
                      onClick={() => changeProcessing("pause")}
                      type="button"
                    >
                      <Icon.Pause /> {selected.processingControl?.desiredState === "paused" ? "Pause requested" : "Pause"}
                    </button>
                  ) : selected.processing?.state === "paused" ? (
                    <button
                      className="primary-action"
                      disabled={Boolean(busy) || selected.availability !== "available" || selected.processingControl?.desiredState === "running"}
                      onClick={() => changeProcessing("resume")}
                      type="button"
                    >
                      <Icon.Play /> {selected.processingControl?.desiredState === "running" ? "Resume requested" : "Resume"}
                    </button>
                  ) : selected.processing?.state === "failed" ? (
                    <button
                      className="primary-action"
                      disabled={Boolean(busy) || selected.availability !== "available" || !selectedSourceIsSchedulable}
                      onClick={() => changeProcessing("resume")}
                      type="button"
                    >
                      <Icon.Play /> Restart
                    </button>
                  ) : selectedIsLocal && selected.processing?.state === "completed" ? (
                    <button className="secondary-action" disabled={Boolean(busy)}
                      onClick={() => changeProcessing("resume")} type="button">Rescan source folder</button>
                  ) : null}
                </div>
              </header>

              {selected.availability !== "available" ? (
                <p className="notice error">This catalog is unavailable at its attached location. Detach it, then attach its new folder if it was moved.</p>
              ) : null}

              <Progress catalog={selected} />

              <CatalogCuration key={selected.id} catalogId={selected.id} token={token}
                sourceKind={selected.sourceConfig?.kind}
                inventoryVersion={selectedIsLocal && selected.processing?.state === "completed"
                  ? `${selected.processingControl?.revision}:${selected.processing.updatedAt}`
                  : null} />

              <section className="catalog-detail-section" aria-labelledby="catalog-source-title">
                <h3 id="catalog-source-title">Source configuration</h3>
                {selected.sourceConfig ? (
                  <dl className="catalog-definition-list">
                    <div><dt>Kind</dt><dd>{selected.sourceConfig.kind}</dd></div>
                    <div><dt>Paths</dt><dd>{selected.sourceConfig.paths?.map((path) => <code key={path}>{path}</code>)}</dd></div>
                    <div><dt>Options</dt><dd><code>{JSON.stringify(selected.sourceConfig.options ?? {})}</code></dd></div>
                  </dl>
                ) : <p className="muted">No source has been configured yet. <HelpLink topic="dataset-catalogs" anchor="source-configuration" /></p>}
              </section>

              {!selectedIsLocal ? <section className="catalog-detail-section" aria-labelledby="catalog-analyzers-title">
                <h3 id="catalog-analyzers-title">Analyzer configuration</h3>
                <form className="catalog-analyzer-form" onSubmit={saveAnalyzerConfig}>
                  <div className="catalog-analyzer-toggles">
                    {[
                      ["structuredAnalysisEnabled", "Structured person, face, and pose analysis"],
                      ["visionAnalysisEnabled", "Vision classification and tags"],
                      ["semanticEmbeddingsEnabled", "Semantic embeddings"],
                    ].map(([field, label]) => (
                      <label key={field}>
                        <input
                          checked={Boolean(analyzerDraft[field])}
                          disabled={
                            selected.availability !== "available"
                            || (field !== "structuredAnalysisEnabled" && !analyzerDraft.structuredAnalysisEnabled)
                          }
                          onChange={(event) => setAnalyzerDraft((current) => ({
                            ...current,
                            [field]: event.target.checked,
                            ...(field === "structuredAnalysisEnabled" && !event.target.checked
                              ? { visionAnalysisEnabled: false, semanticEmbeddingsEnabled: false }
                              : {}),
                          }))}
                          type="checkbox"
                        />
                        <span>{label}</span>
                      </label>
                    ))}
                  </div>
                  {/* Structured analysis is the only analyzer with weight prerequisites, and both of
                      its resolvers went cache-only in epic 17625 (`require_detector_weights`,
                      `require_dwpose_weights`) — so an analysis run on a machine without them dies
                      at the worker with an install error this screen otherwise gives no way to act
                      on. The face stack is NOT listed: `ensure_face_stack_dir` still provisions
                      itself, so it is not a prerequisite the user has to satisfy first. */}
                  {analyzerDraft.structuredAnalysisEnabled ? (
                    <RequiredModelsNotice
                      detail="Structured analysis runs locally on the native worker; the other analyzers are unaffected."
                      feature="Structured person, face, and pose analysis"
                      models={missingStructuredModels}
                      onDownload={createModelDownloadJob}
                      onOpenModels={setActiveView ? () => setActiveView("Models") : undefined}
                    />
                  ) : null}
                  <div className="catalog-analyzer-thresholds">
                    {ANALYZER_THRESHOLD_FIELDS.map(([field, label, max]) => (
                      <label className="settings-field" key={field}>
                        <span>{label}</span>
                        <input
                          aria-label={label}
                          disabled={selected.availability !== "available"}
                          max={max ?? undefined}
                          min="0"
                          onChange={(event) => setAnalyzerDraft((current) => ({
                            ...current,
                            thresholds: {
                              ...current.thresholds,
                              [field]: Number(event.target.value),
                            },
                          }))}
                          required
                          step="0.01"
                          type="number"
                          value={analyzerDraft.thresholds[field]}
                        />
                      </label>
                    ))}
                  </div>
                  <p className="field-hint">
                    Saved per catalog for the next analysis run. Changing settings does not start processing.
                  </p>
                  <button
                    className="secondary-action strong"
                    disabled={Boolean(busy) || selected.availability !== "available"}
                    type="submit"
                  >
                    Save analyzer settings
                  </button>
                </form>
                <div className="catalog-analysis-run">
                  <label className="settings-field">
                    <span>Analysis GPU</span>
                    <input
                      aria-label="Analysis GPU"
                      onChange={(event) => setAnalysisGpu(event.target.value)}
                      placeholder="auto, mlx, or gpu-0"
                      value={analysisGpu}
                    />
                    <small className="field-hint">
                      Use auto for scheduler selection, or enter a worker GPU id.
                    </small>
                  </label>
                  <button
                    className="primary-action"
                    disabled={
                      Boolean(busy)
                      || selected.availability !== "available"
                      || selected.processing?.state === "running"
                    }
                    onClick={runAnalysis}
                    type="button"
                  >
                    <Icon.Play /> Run analysis
                  </button>
                  <p className="field-hint">
                    Fetches images, runs structured filters, then sends survivors only to enabled vision and embedding analyzers.
                  </p>
                </div>
                <h4>Recorded analyzer versions</h4>
                {analyzerEntries.length ? (
                  <dl className="catalog-definition-list">
                    {analyzerEntries.map(([name, version]) => <div key={name}><dt>{name}</dt><dd><code>{version}</code></dd></div>)}
                  </dl>
                ) : <p className="muted">No analyzers have recorded a version yet. <HelpLink topic="dataset-catalogs" anchor="analyzer-configuration" /></p>}
              </section> : null}

              <section className="catalog-detail-section">
                <h3>Storage</h3>
                <div className="catalog-metric-grid">
                  <span><strong>{formatBytes(selected.storage?.databaseBytes)}</strong>Database</span>
                  <span><strong>{formatBytes(selected.storage?.manifestBytes)}</strong>Manifest</span>
                  <span><strong>{formatBytes(selected.storage?.artifactBytes)}</strong>Artifacts</span>
                  <span><strong>{formatBytes(selected.storage?.totalBytes)}</strong>Total</span>
                </div>
              </section>

              <section className="catalog-danger-zone" aria-labelledby="catalog-danger-title">
                <div>
                  <h3 id="catalog-danger-title">Catalog lifecycle</h3>
                  <p>Detach keeps every file. Delete on disk permanently removes the catalog database and generated artifacts.</p>
                </div>
                <div className="catalog-detail-actions">
                  <button className="secondary-action" disabled={Boolean(busy)} onClick={detach} type="button">Detach</button>
                  <button className="danger-action" disabled={Boolean(busy)} onClick={deleteOnDisk} type="button">Delete on disk</button>
                </div>
              </section>
            </>
          )}
        </div>
      </section>
    </div>
  );
}
