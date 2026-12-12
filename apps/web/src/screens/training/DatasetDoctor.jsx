import React from "react";
import { createPortal } from "react-dom";
import { errorMessage } from "../../errorMessage.js";
import { Icon } from "../../components/Icons.jsx";

import {
  aestheticScore,
  alignmentPercent,
  captionAlignmentFlaggedItemIds,
  cropLossFlaggedItemIds,
  datasetDoctorSummary,
  datasetRecommendations,
  diversityPercent,
  duplicateRemovalItemIds,
  flagMetric,
  flagReason,
  gateMeta,
  itemBadge,
  lowResolutionFlaggedItemIds,
  metadataStrippableItemIds,
  nearDuplicateClusterLabel,
  nearDuplicateClusters,
  primaryReason,
  technicalPercent,
} from "../../training/datasetReadiness.js";

// Dataset Doctor surface (sc-6534): the plain-language readiness readout, the
// per-thumbnail quality badge, and the Advanced raw-metric list. All presentational
// — it renders the server's readiness report (sc-6533); the view-model shaping and
// copy live in datasetReadiness.js so they stay unit-tested.

// Per-thumbnail badge: ✓ good / ⚠ needs attention / ✕ likely to hurt, plus a neutral
// "·" for an item the report hasn't covered yet (just added, or first fetch in flight).
// The tooltip carries the one plain-language reason behind the worst flag.
export function ReadinessBadge({ entry, loading = false }) {
  const badge = itemBadge(entry, { loading });
  let reason;
  if (loading && !entry) {
    reason = "Checking…";
  } else if (!entry) {
    reason = "Not assessed yet";
  } else {
    reason = primaryReason(entry) || "Looks good";
  }
  return (
    <span
      className={`dataset-doctor-badge tone-${badge.tone}`}
      title={reason}
      aria-label={reason === badge.label ? badge.label : `${badge.label} — ${reason}`}
    >
      {badge.symbol}
    </span>
  );
}

// Findings that can't be dismissed: a decode failure is untrainable, and count is dataset-level
// (sc-6534). The server also strips these from any ack, but the UI shouldn't offer the affordance.
const NON_DISMISSABLE = new Set(["decode", "count"]);

// The Advanced raw-metric list for one flagged item (the editor IS the advanced
// surface). Shows each flag's plain reason, the measured value vs. threshold, and a per-image
// override (sc-6534): Dismiss a finding to drop it from the badge/readout/gate, or Undo to restore
// it. A dismissed finding stays listed, struck-through, so the choice is visible.
export function ReadinessFlagDetails({ entry, onToggle, dismissLabel = "Dismiss" }) {
  const flags = entry?.flags ?? [];
  if (!flags.length) {
    return null;
  }
  return (
    <ul className="dataset-doctor-flags" aria-label="Quality findings">
      {flags.map((flag, index) => {
        const metric = flagMetric(flag);
        const hasValue = Number.isFinite(metric.value);
        const hasThreshold = Number.isFinite(metric.threshold);
        const dismissed = Boolean(flag.acknowledged);
        const tone = dismissed
          ? "dismissed"
          : flag.severity === "fatal"
            ? "fatal"
            : flag.severity === "warn"
              ? "warn"
              : "good";
        const canToggle = typeof onToggle === "function" && !NON_DISMISSABLE.has(flag.check);
        return (
          <li className={`tone-${tone}${dismissed ? " dismissed" : ""}`} key={`${flag.check}-${index}`}>
            <div className="dataset-doctor-flag-text">
              <span className="dataset-doctor-flag-reason">{flagReason(flag)}</span>
              {hasValue || hasThreshold ? (
                <span className="dataset-doctor-flag-metric">
                  {metric.label}: {hasValue ? round(metric.value) : "—"}
                  {hasThreshold ? ` (threshold ${round(metric.threshold)})` : ""}
                </span>
              ) : null}
            </div>
            {canToggle ? (
              <button
                className="dataset-doctor-flag-toggle"
                onClick={() => onToggle(flag.check, !dismissed)}
                type="button"
              >
                {dismissed ? "Undo" : dismissLabel}
              </button>
            ) : null}
          </li>
        );
      })}
    </ul>
  );
}

// Near-duplicate cluster view (sc-8564): each "similar to other photos" warning becomes a named
// group — the specific other photos it refers to, shown as thumbnails with a similarity label —
// instead of an anonymous count, so the user can decide which to keep. `renderThumbnail(itemId)` is
// a render-prop: the parent owns image URLs (this file stays presentational, like the rest of it).
// Automatic dedupe remains scoped to exact/pHash copies. Manual selection is available for
// every group, including CLIP similarity, so the user can choose which photos to keep.
export function NearDuplicateClusters({ report, ...props }) {
  const clusters = nearDuplicateClusters(report);
  if (!clusters.length) {
    return null;
  }
  return (
    <div className="dataset-doctor-nearups" aria-label="Near-duplicate groups">
      {clusters.map((cluster, index) => (
        <NearDuplicateGroup
          key={cluster.itemIds.join("+") || index}
          cluster={cluster}
          {...props}
        />
      ))}
    </div>
  );
}

function NearDuplicateGroup({ cluster, renderThumbnail, itemLabel = (id) => id, onRemoveDuplicates, onDeleteSelected, busy = false }) {
  const [selected, setSelected] = React.useState(new Set());
  const [deleting, setDeleting] = React.useState(false);
  const [error, setError] = React.useState("");
  const canSelect = typeof onDeleteSelected === "function";
  const disabled = busy || deleting;
  const selectedIds = cluster.itemIds.filter((id) => selected.has(id));

  async function deleteSelected() {
    if (disabled || !selectedIds.length) return;
    setDeleting(true);
    setError("");
    try {
      const result = await onDeleteSelected(selectedIds);
      if (result !== false) setSelected(new Set());
    } catch (error) {
      setError(errorMessage(error, "Could not delete the selected images."));
    } finally {
      setDeleting(false);
    }
  }

  return (
    <div className={`dataset-doctor-nearup kind-${cluster.kind}`} role="group" aria-label={nearDuplicateClusterLabel(cluster)}>
      <div className="dataset-doctor-nearup-head">
        <span className="dataset-doctor-nearup-label">{nearDuplicateClusterLabel(cluster)}</span>
        <div className="dataset-doctor-nearup-actions">
          {cluster.removableItemIds.length && typeof onRemoveDuplicates === "function" ? (
            <button type="button" className="secondary-action" disabled={disabled} onClick={() => onRemoveDuplicates(cluster.removableItemIds)}>
              Remove {cluster.removableItemIds.length}{" "}
              {cluster.removableItemIds.length === 1 ? "extra" : "extras"} (keeps the sharpest)
            </button>
          ) : null}
          {canSelect ? (
            <button type="button" className="secondary-action" disabled={disabled || !selectedIds.length} onClick={deleteSelected}
              title="Delete selected images from this dataset. Library originals are kept.">
              {deleting ? "Deleting…" : `Delete selected (${selectedIds.length})`}
            </button>
          ) : null}
        </div>
      </div>
      <div className="dataset-doctor-nearup-thumbs">
        {cluster.itemIds.map((itemId) => (
          <NearDuplicateThumbnail key={itemId} label={itemLabel(itemId)} selected={selected.has(itemId)}
            disabled={disabled} selectable={canSelect}
            onToggle={() => setSelected((current) => {
              const next = new Set(current);
              if (next.has(itemId)) next.delete(itemId);
              else next.add(itemId);
              return next;
            })}
            renderThumbnail={() => renderThumbnail?.(itemId)} />
        ))}
      </div>
      {error ? <div role="alert">{error}</div> : null}
    </div>
  );
}

const NEAR_DUPLICATE_PREVIEW_SIZE = 48 * 4;

function NearDuplicateThumbnail({ label, selected, disabled, selectable, onToggle, renderThumbnail }) {
  const [preview, setPreview] = React.useState(null);
  function showPreview(event) {
    const rect = event.currentTarget.getBoundingClientRect();
    const size = Math.min(NEAR_DUPLICATE_PREVIEW_SIZE, window.innerWidth - 16, window.innerHeight - 16);
    const below = rect.bottom + 8;
    setPreview({
      width: size,
      height: size,
      left: Math.max(8, Math.min(rect.left + rect.width / 2 - size / 2, window.innerWidth - size - 8)),
      top: below + size <= window.innerHeight - 8 ? below : Math.max(8, rect.top - size - 8),
    });
  }
  const showingPreview = preview !== null;
  React.useEffect(() => {
    if (!showingPreview) return;
    const hide = () => setPreview(null);
    window.addEventListener("scroll", hide, true);
    window.addEventListener("resize", hide);
    return () => {
      window.removeEventListener("scroll", hide, true);
      window.removeEventListener("resize", hide);
    };
  }, [showingPreview]);

  return (
    <label className={`dataset-doctor-nearup-thumb${selected ? " selected" : ""}`}
      tabIndex={selectable ? undefined : 0} aria-label={selectable ? undefined : label}
      onMouseEnter={showPreview} onMouseLeave={() => setPreview(null)}
      onFocus={showPreview} onBlur={() => setPreview(null)}
      onKeyDown={(event) => { if (event.key === "Escape") setPreview(null); }}>
      {renderThumbnail()}
      {selectable ? <input type="checkbox" checked={selected} disabled={disabled} onChange={onToggle} aria-label={`Select ${label}`} /> : null}
      {preview ? createPortal(
        <div className="dataset-doctor-nearup-preview" style={preview} role="img" aria-label={`Preview of ${label}`}>
          {renderThumbnail()}
        </div>, document.body,
      ) : null}
    </label>
  );
}

// Per-metric distributions for the Advanced surface (sc-6534), drawn from the report's
// `distributions` payload — sharpness and the two clip fractions, each a small histogram with the
// threshold marked. Renders nothing until any item has scalars.
const DISTRIBUTION_METRICS = [
  { key: "blurVariance", label: "Sharpness" },
  { key: "shadowClip", label: "Shadow clipping" },
  { key: "highlightClip", label: "Highlight clipping" },
];

export function DatasetDoctorDistributions({ report }) {
  const distributions = report?.distributions;
  if (!distributions) {
    return null;
  }
  const charts = DISTRIBUTION_METRICS.filter(({ key }) => distributions[key]?.values?.length);
  if (!charts.length) {
    return null;
  }
  return (
    <div className="dataset-doctor-distributions" aria-label="Metric distributions">
      {charts.map(({ key, label }) => (
        <MetricHistogram key={key} label={label} metric={distributions[key]} />
      ))}
    </div>
  );
}

const HISTOGRAM_BINS = 10;

function MetricHistogram({ label, metric }) {
  const values = metric.values ?? [];
  const threshold = Number.isFinite(metric.threshold) ? metric.threshold : null;
  const lo = Math.min(...values, threshold ?? Infinity);
  const hi = Math.max(...values, threshold ?? -Infinity);
  const span = hi - lo || 1;
  const counts = new Array(HISTOGRAM_BINS).fill(0);
  for (const value of values) {
    const idx = Math.min(HISTOGRAM_BINS - 1, Math.max(0, Math.floor(((value - lo) / span) * HISTOGRAM_BINS)));
    counts[idx] += 1;
  }
  const peak = Math.max(...counts, 1);
  const thresholdPct = threshold == null ? null : Math.max(0, Math.min(100, ((threshold - lo) / span) * 100));
  return (
    <div className="dataset-doctor-histogram">
      <span className="dataset-doctor-histogram-label">
        {label}
        <span className="dataset-doctor-histogram-hint">{metric.higherIsBetter ? "higher is better" : "lower is better"}</span>
      </span>
      <div className="dataset-doctor-histogram-bars">
        {counts.map((count, index) => (
          <span
            className="dataset-doctor-histogram-bar"
            key={index}
            style={{ height: `${(count / peak) * 100}%` }}
          />
        ))}
        {thresholdPct == null ? null : (
          <span
            className="dataset-doctor-histogram-threshold"
            style={{ left: `${thresholdPct}%` }}
            title={`threshold ${metric.threshold}`}
          />
        )}
      </div>
    </div>
  );
}

// The Doctor collapsed to one line on the Data Sets page (SW-7467): the ready count and the report's
// finding counts, with a Review findings toggle that reveals the full readout (rendered by the caller
// under `controlsId`). Before the first report arrives it says the check is running instead.
export function DatasetDoctorSummary({
  report,
  loading = false,
  progress = null,
  readyCount = 0,
  itemCount = 0,
  expanded = false,
  onToggle,
  controlsId,
}) {
  const counts = report?.counts ?? {};
  const checking = loading
    ? progress?.total > 0 ? `Checking dataset… ${progress.checked} of ${progress.total} images` : "Checking dataset…"
    : "";
  const tone = report ? gateMeta(report.gate).tone : "pending";
  return (
    <div className={`dataset-doctor-line tone-${tone}`} role="group" aria-label="Dataset Doctor summary">
      <span className="dataset-doctor-band-icon" aria-hidden="true">
        <Icon.Stethoscope size={16} />
      </span>
      <strong>Dataset Doctor</strong>
      {report ? (
        <span className="dataset-doctor-line-ready">
          <span className="dataset-num">{readyCount}</span> of <span className="dataset-num">{itemCount}</span> ready
        </span>
      ) : null}
      {report && counts.fatal ? (
        <span className="dataset-doctor-line-count tone-fatal"><span className="dataset-num">{counts.fatal}</span> blocking</span>
      ) : null}
      {report && counts.warn ? (
        <span className="dataset-doctor-line-count tone-warn"><span className="dataset-num">{counts.warn}</span> to review</span>
      ) : null}
      {report && !counts.fatal && !counts.warn ? <span className="dataset-doctor-line-count">No findings</span> : null}
      {checking ? <span className="dataset-doctor-line-checking">{checking}</span> : null}
      {report ? (
        <button
          aria-controls={controlsId}
          aria-expanded={expanded}
          className="secondary-action dataset-doctor-line-toggle"
          onClick={onToggle}
          type="button"
        >
          Review findings
          <Icon.ChevDown size={14} />
        </button>
      ) : null}
    </div>
  );
}

// The friendly readout shown before the build/train actions: gate headline, a
// technical-quality meter, the summary sentence, and severity-count chips. Renders
// nothing for an unsaved draft (no report, not loading) so the panel isn't noisy
// before there's anything to assess.
export function DatasetDoctorReadout({
  report,
  loading = false,
  progress = null,
  compact = false,
  onRecaptionFlagged,
  onRemoveDuplicates,
  onUpscaleLowRes,
  onSmartCrop,
  onStripExif,
  onAnalyzeDataset,
  onAnalyzeFaces,
}) {
  const checking = loading && progress?.total > 0
    ? `Checking dataset… ${progress.checked} of ${progress.total} images`
    : "";
  if (!report) {
    if (loading) {
      return (
        <div className="dataset-doctor dataset-doctor-pending" aria-label="Dataset Doctor">
          {checking || "Checking dataset…"}
        </div>
      );
    }
    return null;
  }
  const gate = gateMeta(report.gate);
  const technical = technicalPercent(report);
  // Tier-1 (sc-6535): absent until the embedding job has run, so the Variety meter only appears
  // once the report carries a diversity sub-score.
  const diversity = diversityPercent(report);
  // Caption alignment (sc-6537): absent until current-caption text embeddings are available.
  const alignment = alignmentPercent(report);
  // Aesthetic (sc-6537): STYLE datasets only — `null` for person/object, so the meter is style-scoped.
  const aesthetic = aestheticScore(report);
  const counts = report.counts ?? {};
  // sc-6537: items whose caption looks misaligned — the targets for the re-caption action. Empty
  // unless a consumer wired `onRecaptionFlagged` (so the compact readout never shows the button).
  const recaptionFlaggedIds =
    typeof onRecaptionFlagged === "function" ? captionAlignmentFlaggedItemIds(report) : [];
  // sc-6539: exact/near-duplicate copies the one-tap action would drop (keeping the sharpest of each).
  // Empty unless a consumer wired `onRemoveDuplicates`, so the compact readout stays button-free there.
  const removeDuplicateIds =
    typeof onRemoveDuplicates === "function" ? duplicateRemovalItemIds(report) : [];
  // sc-6539: sub-target images the one-tap upscale would enlarge (Real-ESRGAN). Empty unless a
  // consumer wired `onUpscaleLowRes`.
  const lowResIds =
    typeof onUpscaleLowRes === "function" ? lowResolutionFlaggedItemIds(report) : [];
  // sc-6539: extreme-aspect images the one-tap smart-crop would trim toward a trainable aspect.
  const cropLossIds =
    typeof onSmartCrop === "function" ? cropLossFlaggedItemIds(report) : [];
  // sc-6539: EXIF-strip targets only items whose stored file can still carry metadata (not yet a
  // normalized metadata-free PNG) — so once an item is stripped it drops out and the action stops
  // re-appearing. Empty unless a consumer wired `onStripExif`.
  const stripExifIds =
    typeof onStripExif === "function" ? metadataStrippableItemIds(report) : [];
  const stripExifCount = stripExifIds.length;
  // sc-6535: the CLIP analysis is the kind-agnostic analysis trigger — it embeds every photo to light
  // up the Variety / aesthetic / off-style-outlier / caption-alignment readout. An analysis prerequisite,
  // not a fix on flagged items, so it shows whenever wired (re-running is valid after a dataset edit).
  const canAnalyzeDataset = typeof onAnalyzeDataset === "function";
  // sc-6538: the face check is a PERSON-only analysis trigger, not a fix on flagged items — it runs the
  // SCRFD+ArcFace pass that produces the face sidecar the identity / no-face / small-subject checks read.
  // So it shows for a person dataset whenever wired, regardless of whether face findings exist yet.
  const canAnalyzeFaces = report.kind === "person" && typeof onAnalyzeFaces === "function";
  // sc-6540: kind-aware next-steps the user must do by hand (acquire/replace) — distinct from the
  // one-tap action buttons above.
  const recommendations = compact ? [] : datasetRecommendations(report);
  return (
    <div className={`dataset-doctor tone-${gate.tone}${compact ? " compact" : ""}`} aria-label="Dataset Doctor">
      {/* The report below is from before the images being checked now. */}
      {checking ? <p className="dataset-doctor-summary">{checking}</p> : null}
      <div className="dataset-doctor-head">
        <span className="dataset-doctor-gate">{gate.label}</span>
        {Number.isFinite(technical) ? (
          <span
            className="dataset-doctor-meter"
            role="meter"
            aria-label="Technical pass rate"
            aria-valuemin={0}
            aria-valuemax={100}
            aria-valuenow={technical}
            title={`${technical}% of photos pass the technical checks`}
          >
            <span className="dataset-doctor-meter-fill" style={{ width: `${technical}%` }} />
          </span>
        ) : null}
        {Number.isFinite(diversity) ? (
          <span
            className="dataset-doctor-meter dataset-doctor-meter-variety"
            role="meter"
            aria-label="Variety score"
            aria-valuemin={0}
            aria-valuemax={100}
            aria-valuenow={diversity}
            title={`Variety ${diversity}% — how visually varied the set is`}
          >
            <span className="dataset-doctor-meter-fill" style={{ width: `${diversity}%` }} />
          </span>
        ) : null}
        {Number.isFinite(alignment) ? (
          <span
            className="dataset-doctor-meter dataset-doctor-meter-alignment"
            role="meter"
            aria-label="Caption match score"
            aria-valuemin={0}
            aria-valuemax={100}
            aria-valuenow={alignment}
            title={`Caption match score ${alignment}% — based on current-caption image/text similarity`}
          >
            <span className="dataset-doctor-meter-fill" style={{ width: `${alignment}%` }} />
          </span>
        ) : null}
        {Number.isFinite(aesthetic) ? (
          <span
            className="dataset-doctor-meter dataset-doctor-meter-aesthetic"
            role="meter"
            aria-label="Aesthetic score"
            aria-valuemin={0}
            aria-valuemax={10}
            aria-valuenow={aesthetic}
            title={`Aesthetic ${aesthetic} / 10 — visual polish (style sets, advisory)`}
          >
            <span
              className="dataset-doctor-meter-fill"
              style={{ width: `${Math.round(aesthetic * 10)}%` }}
            />
          </span>
        ) : null}
      </div>
      <p className="dataset-doctor-summary">{datasetDoctorSummary(report)}</p>
      {!compact && (counts.warn || counts.fatal) ? (
        <div className="dataset-doctor-counts">
          {counts.fatal ? <span className="tone-fatal">{counts.fatal} blocking</span> : null}
          {counts.warn ? <span className="tone-warn">{counts.warn} to review</span> : null}
        </div>
      ) : null}
      {recaptionFlaggedIds.length ||
      removeDuplicateIds.length ||
      lowResIds.length ||
      cropLossIds.length ||
      stripExifCount ||
      canAnalyzeDataset ||
      canAnalyzeFaces ? (
        <div className="dataset-doctor-actions">
          {removeDuplicateIds.length ? (
            <button
              type="button"
              className="secondary-action"
              onClick={() => onRemoveDuplicates(removeDuplicateIds)}
            >
              Remove {removeDuplicateIds.length}{" "}
              {removeDuplicateIds.length === 1 ? "duplicate" : "duplicates"} (keeps the sharpest)
            </button>
          ) : null}
          {lowResIds.length ? (
            <button
              type="button"
              className="secondary-action"
              onClick={() => onUpscaleLowRes(lowResIds)}
            >
              Upscale {lowResIds.length} low-res{" "}
              {lowResIds.length === 1 ? "image" : "images"}
            </button>
          ) : null}
          {cropLossIds.length ? (
            <button
              type="button"
              className="secondary-action"
              onClick={() => onSmartCrop(cropLossIds)}
            >
              Smart-crop {cropLossIds.length}{" "}
              {cropLossIds.length === 1 ? "image" : "images"}
            </button>
          ) : null}
          {stripExifCount ? (
            <button type="button" className="secondary-action" onClick={() => onStripExif(stripExifIds)}>
              Strip metadata from {stripExifCount}{" "}
              {stripExifCount === 1 ? "image" : "images"}
            </button>
          ) : null}
          {recaptionFlaggedIds.length ? (
            <button
              type="button"
              className="secondary-action"
              onClick={() => onRecaptionFlagged(recaptionFlaggedIds)}
            >
              Re-caption {recaptionFlaggedIds.length}{" "}
              {recaptionFlaggedIds.length === 1 ? "mismatched image" : "mismatched images"}
            </button>
          ) : null}
          {canAnalyzeDataset ? (
            <button type="button" className="secondary-action" onClick={() => onAnalyzeDataset()}>
              Analyze photos
            </button>
          ) : null}
          {canAnalyzeFaces ? (
            <button type="button" className="secondary-action" onClick={() => onAnalyzeFaces()}>
              Check faces
            </button>
          ) : null}
        </div>
      ) : null}
      {recommendations.length ? (
        <ul className="dataset-doctor-recommendations" aria-label="Recommendations">
          {recommendations.map((rec) => (
            <li key={rec.id} className={`dataset-doctor-rec tone-${rec.tone}`}>
              {rec.text}
            </li>
          ))}
        </ul>
      ) : null}
    </div>
  );
}

// Round a raw metric for display — duplicates keep many decimals (Hamming is an int),
// so keep it tidy without hiding meaningful precision on the sub-one fractions.
function round(value) {
  if (!Number.isFinite(value)) {
    return value;
  }
  if (Number.isInteger(value)) {
    return value;
  }
  return Math.abs(value) < 1 ? Number(value.toFixed(3)) : Math.round(value);
}
