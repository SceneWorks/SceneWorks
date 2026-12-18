import { formatMemoryWarning } from "../api/jobs.js";
import { useMediaTicket } from "../hooks/useMediaTicket.js";
import { canContinueTraining, ContinueTrainingAction } from "./ContinueTrainingAction.jsx";
import { AssetVedaOutcome, VedaOutcome } from "./VedaOutcome.jsx";
import React, { useEffect, useMemo, useState } from "react";
import { trackedLazy, trackedLazyImport } from "./LazyScreen.jsx";
import { actionStatuses, terminalStatuses } from "../jobTypes.js";
import { formatSeconds, liveElapsedSeconds, percent } from "../formatting.js";
// m:ss transport clock — shared with the Audio Studio's take deck (epic 14361) so both
// transports read the same way.
import { formatClock } from "../audioTakes.js";
import { useAppLive, useAppStatic } from "../context/AppContext.js";
import {
  livePreviewPlaceholderAssets,
  livePreviewState,
  modelForJob,
  previewBackendForWorker,
} from "../previewSupport.js";
import { useScreenActive } from "../context/ScreenActiveContext.js";
import { deriveWorkerHardware, findWorkerForJob, liveMeters } from "../workers.js";
import { AssetMedia, AssetThumbnail, assetUrl, posterUrl, suppressThumbnailContextMenu } from "./assetMedia.jsx";
import { LikenessBadge } from "./LikenessBadge.jsx";
import { AudioTrackBadge } from "./AudioTrackBadge.jsx";
import { assetBatchIndex } from "../jobResultAssets.js";
import { ModelAttribution } from "./ModelAttribution.jsx";
// A failed job's link to the memory admission topic (SW-7505). It loads only for a card with an
// error, which keeps the help link out of the initial bundle; a chunk that fails to load shows none.
const MemoryRefusalHelp = React.lazy(() => trackedLazyImport(() => import("./MemoryRefusalHelp.jsx"))
  .then((module) => ({ default: module.MemoryRefusalHelp }), () => ({ default: () => null })));
// Keep chunk failures local to this optional result detail. A retry must create a new lazy
// component: React.lazy caches rejected imports as well as successful ones.
export class PrefixKvCacheDetailBoundary extends React.Component {
  static loadDetail() {
    return import("./PrefixKvCacheDetail.jsx");
  }

  createDetail = () => trackedLazy(() => PrefixKvCacheDetailBoundary.loadDetail(), "PrefixKvCacheDetail");

  state = { error: null, Detail: this.createDetail() };

  static getDerivedStateFromError(error) {
    return { error };
  }

  render() {
    if (this.state.error) {
      return (
        <div role="alert">
          Prompt cache details could not be loaded.{" "}
          <button type="button" onClick={() => this.setState({ error: null, Detail: this.createDetail() })}>
            Try again
          </button>
        </div>
      );
    }
    const { Detail } = this.state;
    return (
      <React.Suspense fallback={<p role="status">Loading prompt cache details…</p>}>
        <Detail job={this.props.job} />
      </React.Suspense>
    );
  }
}

// Visible active job cards share a clock, starting and stopping it with the first
// and last subscriber. Each card still owns its saved display time while hidden.
const elapsedClockSubscribers = new Set();
let elapsedClockTimer = null;

function subscribeElapsedClock(listener) {
  elapsedClockSubscribers.add(listener);
  listener(Date.now());
  if (elapsedClockTimer === null) {
    elapsedClockTimer = window.setInterval(() => {
      const now = Date.now();
      for (const subscriber of elapsedClockSubscribers) subscriber(now);
    }, 1000);
  }
  return () => {
    elapsedClockSubscribers.delete(listener);
    if (!elapsedClockSubscribers.size && elapsedClockTimer !== null) {
      window.clearInterval(elapsedClockTimer);
      elapsedClockTimer = null;
    }
  };
}

// Live-ticking elapsed seconds for in-flight jobs. Re-exported here after the
// sc-2093 cleanup deleted the legacy JobProgress.jsx that originally housed it.
export function useLiveJobElapsedSeconds(job) {
  const active = !terminalStatuses.has(job.status) && Boolean(job.startedAt);
  // Page unmount disposes the timer. Also honor explicit visibility overrides
  // when a card is embedded in a hidden panel within the active page.
  const screenActive = useScreenActive();
  const [nowMs, setNowMs] = useState(() => Date.now());

  useEffect(() => {
    if (!active || !screenActive) {
      return undefined;
    }
    // Snap to the current time immediately so a card that just became visible again
    // shows the correct elapsed value without waiting for the first 1s tick.
    return subscribeElapsedClock(setNowMs);
  }, [active, screenActive, job.startedAt]);

  return liveElapsedSeconds(job, nowMs);
}

// WorkerProgressCard — unified worker/job progress component (sc-2083).
// Renders the same 6-row skeleton everywhere (Image Studio, Video Studio,
// Queue, Training Studio, Character Angle Set, Model/LoRA Import). The
// thumbnail region is added in sc-2084; this slice covers everything above
// it. See docs/design/worker-progress-card.md.

const MAX_ATTEMPTS = 5;
const PROMPT_TITLE_TRUNCATE = 80;
const SHORT_PROMPT_TITLE_TRUNCATE = 60;

// Human label for the Job Type chip. Keep this aligned with the design spec
// table at docs/design/worker-progress-card.md and the enum in jobTypes.js.
const JOB_TYPE_CHIP = {
  image_generate: "Generate Image",
  image_edit: "Generate Image",
  image_vqa: "Generate Image",
  image_interleave: "Generate Image",
  image_ai_analysis: "Analyze for AI",
  video_generate: "Generate Video",
  video_extend: "Generate Video",
  video_bridge: "Generate Video",
  video_upscale: "Upscale Video",
  audio_generate: "Generate Audio",
  person_replace: "Person Replace",
  lora_train: "Training Run",
  ref_mod_create: "Create RefMod",
  ref_mod_batch_create: "Create RefMods",
  ref_mod_import: "Import RefMods",
  training_caption: "Dataset Captioning",
  model_download: "Model Import",
  model_import: "Model Import",
  model_convert: "Model Import",
  lora_import: "LoRA Import",
  prompt_refine: "Prompt Refine",
  person_detect: "Person Detect",
  person_track: "Person Track",
  person_segment: "Person Segment",
};

// CSS modifier slug per type (lowercased + dash-cased) for the chip color.
function chipModifier(type) {
  return String(type ?? "job").replaceAll("_", "-");
}

// Status badge label per design spec.
const STATUS_LABEL = {
  queued: "Queued",
  // Accepted but awaiting the API-side async prompt rewrite (Ideogram 4 auto-caption, sc-9120)
  // before it becomes claimable. Non-terminal, so the card renders it as an in-flight job.
  pending_caption: "Preparing prompt",
  pending_workflow: "Creating source image",
  // The API is still verifying the job's model files (SW-7527); `job.message` carries the bytes.
  pending_verification: "Verifying model files",
  running: "Running",
  completed: "Complete",
  canceled: "Canceled",
  failed: "Failed",
  interrupted: "Interrupted",
};

export function getJobTypeChip(type) {
  return JOB_TYPE_CHIP[type] ?? defaultChipLabel(type);
}

function defaultChipLabel(type) {
  const label = String(type ?? "job").replaceAll("_", " ");
  return label.charAt(0).toUpperCase() + label.slice(1);
}

function truncatePrompt(text, max = PROMPT_TITLE_TRUNCATE) {
  if (!text) return "";
  if (text.length <= max) return text;
  const cut = text.slice(0, max);
  const lastSpace = cut.lastIndexOf(" ");
  return `${(lastSpace > max * 0.6 ? cut.slice(0, lastSpace) : cut).trimEnd()}…`;
}

function promptTitleDetails(job) {
  const payload = job?.payload ?? {};
  switch (job?.type) {
    case "prompt_refine":
      return {
        prefix: "Prompt Refine",
        prompt: payload.prompt ?? "",
        max: SHORT_PROMPT_TITLE_TRUNCATE,
        fallback: "(empty prompt)",
      };
    case "image_generate":
    case "image_edit":
    case "image_vqa":
    case "image_interleave":
      if (payload.characterId && payload.characterName) return null;
      return {
        prefix: "Generate Image",
        prompt: payload.prompt ?? "",
        max: PROMPT_TITLE_TRUNCATE,
        fallback: "(no prompt)",
      };
    case "video_generate":
    case "video_extend":
    case "video_bridge":
      return {
        prefix: "Generate Video",
        prompt: payload.prompt ?? "",
        max: PROMPT_TITLE_TRUNCATE,
        fallback: "(no prompt)",
      };
    case "audio_generate":
      return {
        prefix: "Generate Audio",
        prompt: payload.prompt ?? "",
        max: PROMPT_TITLE_TRUNCATE,
        fallback: "(no prompt)",
      };
    case "person_replace":
      return {
        prefix: "Person Replace",
        prompt: payload.prompt ?? "",
        max: PROMPT_TITLE_TRUNCATE,
        fallback: "(no prompt)",
      };
    default:
      return null;
  }
}

function derivePromptJobTitle(job, truncate) {
  const details = promptTitleDetails(job);
  if (!details) return null;
  const prompt = truncate ? truncatePrompt(details.prompt, details.max) : details.prompt;
  return `${details.prefix} — ${prompt || details.fallback}`;
}

// Title derivation. After sc-2087 lands the server writes `job.title` directly.
// Until then, derive client-side from payload fields per the design spec. The
// fallbacks here intentionally mirror the table at docs/design/worker-progress-card.md
// so behavior matches once the server-side enrichment ships.
export function deriveJobTitle(job, models = []) {
  const payload = job?.payload ?? {};
  // Derive training titles even for saved runs whose server title predates the model label.
  if (job?.type === "lora_train") {
    const loraName = payload.loraName ?? payload.outputName ?? payload.targetName ?? payload.plan?.output?.loraId ?? payload.loraId ?? "(unnamed LoRA)";
    const modelId = payload.plan?.target?.baseModel ?? payload.baseModel ?? payload.model ?? "(unknown model)";
    return `Training Run - ${loraName} - ${models.find((model) => model.id === modelId)?.name ?? modelId}`;
  }
  if (job?.title) return job.title;
  const promptTitle = derivePromptJobTitle(job, true);
  if (promptTitle) return promptTitle;
  switch (job?.type) {
    case "ref_mod_create":
      return `Create RefMod — ${payload.recipe?.name || "(unnamed RefMod)"}`;
    case "ref_mod_batch_create": {
      const items = Array.isArray(payload.items) ? payload.items : [];
      const first = items[0]?.recipe?.name || "(unnamed RefMod)";
      return items.length > 1 ? `Create RefMods — ${first} and ${items.length - 1} more` : `Create RefMods — ${first}`;
    }
    case "ref_mod_import": {
      const items = Array.isArray(payload.items) ? payload.items : [];
      const first = items[0]?.file ?? items[0]?.sourceUrl?.split("/").pop() ?? "";
      if (!first) return "Import RefMod";
      return items.length > 1 ? `Import RefMods — ${first} and ${items.length - 1} more` : `Import RefMod — ${first}`;
    }
    case "training_caption":
      return `Dataset Captioning — ${payload.datasetName ?? payload.datasetId ?? "(unnamed dataset)"}`;
    case "model_download":
    case "model_import":
    case "model_convert":
      return `Model Import — ${payload.modelName ?? payload.filename ?? payload.modelId ?? "(unnamed)"}`;
    case "lora_import":
      return `LoRA Import — ${payload.loraName ?? payload.filename ?? payload.loraId ?? "(unnamed)"}`;
    case "image_generate":
    case "image_edit":
    case "image_vqa":
    case "image_interleave":
      return `Character Turnaround — ${payload.characterName}`;
    case "video_upscale":
      return `Upscale Video — ${payload.displayName || "source clip"}`;
    default:
      return defaultChipLabel(job?.type ?? "job");
  }
}

// Queue cards can opt into revealing the original prompt even when the server's
// human-readable title has already been shortened.
export function deriveFullJobTitle(job, models = []) {
  return derivePromptJobTitle(job, false) ?? deriveJobTitle(job, models);
}

function shortJobId(id) {
  if (!id || id.length <= 12) return id;
  return `${id.slice(0, 6)}…${id.slice(-4)}`;
}

// Per-job static peak meters (set by sc-2086). When absent, in-flight jobs
// fall back to live worker utilization (sc-2082); completed jobs simply hide
// the meters.
function pickMeters(job, worker) {
  const isTerminal = terminalStatuses.has(job.status);
  if (isTerminal) {
    const memUsedPct = Number(job.peakGpuMemoryPct);
    const loadPct = Number(job.peakGpuLoadPct);
    return {
      memUsedPct: Number.isFinite(memUsedPct) ? memUsedPct : null,
      loadPct: Number.isFinite(loadPct) ? loadPct : null,
      source: "peak",
    };
  }
  return { ...liveMeters(worker), source: "live" };
}

function StatusBadge({ status }) {
  const label = STATUS_LABEL[status] ?? defaultChipLabel(status);
  return <span className={`status-badge worker-progress-card__status ${status}`}>{label}</span>;
}

function HardwarePills({ device, gpuLabel, architecture }) {
  if (!device) return null;
  return (
    <div className="worker-progress-card__hw-info">
      <span className="worker-progress-card__pill device">{device}</span>
      {gpuLabel ? <span className="worker-progress-card__hw-name" title={gpuLabel}>{gpuLabel}</span> : null}
      {architecture ? (
        <span className={`worker-progress-card__pill arch arch-${architecture}`}>{architecture}</span>
      ) : null}
    </div>
  );
}

function MeterBar({ label, value }) {
  if (value === null || value === undefined) {
    return (
      <div className="worker-progress-card__meter empty" aria-label={`${label} unknown`}>
        <span className="worker-progress-card__meter-label">{label}</span>
        <span className="worker-progress-card__meter-bar" />
        <span className="worker-progress-card__meter-value">—</span>
      </div>
    );
  }
  const rounded = Math.round(value);
  return (
    <div className="worker-progress-card__meter" aria-label={`${label} ${rounded}%`}>
      <span className="worker-progress-card__meter-label">{label}</span>
      <span className="worker-progress-card__meter-bar">
        <span style={{ width: `${Math.max(0, Math.min(100, value))}%` }} />
      </span>
      <span className="worker-progress-card__meter-value">{rounded}%</span>
    </div>
  );
}

function ProgressBar({ status, progress }) {
  const isTerminal = terminalStatuses.has(status);
  const isRunning = status === "running";
  const numeric = Number(progress);
  const hasValue = Number.isFinite(numeric) && numeric > 0;
  if (!hasValue && isRunning) {
    return <div className="progress-track worker-progress-card__progress indeterminate" aria-label="Working" />;
  }
  if (isTerminal && !hasValue) {
    return null;
  }
  const label = percent(progress);
  return (
    <div className="progress-track worker-progress-card__progress" aria-label={`${label} complete`}>
      <span style={{ width: label }} />
    </div>
  );
}

// Thumbnails region (sc-2084). Five variants — image-grid, video-player,
// audio-player, small-row, hidden — covering Image Studio (large grid), Video
// Studio (single player), Audio Studio (single transport, epic 13400 A5),
// Queue + batch (compact row), and Caption/Import (no thumbnails). Interim
// thumbnails are emitted by image-producing workers in sc-2085; until that
// ships interimAssets is just empty.
const THUMBNAIL_VARIANTS = new Set(["image-grid", "video-player", "audio-player", "small-row", "hidden"]);

// Workers stream one display-only frame at a time as `result.previewFrame`, including a
// thumbnail when an image finishes. Retain frames per slot until the batch commits its assets;
// terminal jobs never show stale previews, and real assets supersede their preview slots.
export function livePreviewInterimAssets(job) {
  const frame = job?.result?.previewFrame;
  if (!frame?.dataUrl || terminalStatuses.has(job.status)) {
    return [];
  }
  const index = frame.imageIndex ?? 0;
  return [{
    id: `live-denoise-preview-${index}`,
    type: "image",
    url: frame.dataUrl,
    __interim: true,
    batchIndex: index,
  }];
}

// Private staged outputs are not catalog assets yet. Keep the latest thumbnail for each
// batch slot across slim ticks and subsequent images, scoped to this job's current attempt.
function useRetainedPreviewAssets(job) {
  const scope = terminalStatuses.has(job.status) ? null :
    JSON.stringify([job.id, job.attempts, job.workerId, job.startedAt]);
  const [[cachedScope, assets], setCache] = useState([scope, []]);
  // Reconcile during render so a new attempt cannot paint a previous attempt's frames.
  if (cachedScope !== scope) {
    setCache([scope, []]);
    return [];
  }
  const incoming = livePreviewInterimAssets(job)[0];
  if (incoming && assets[incoming.batchIndex]?.url !== incoming.url) {
    const next = [...assets];
    next[incoming.batchIndex] = incoming;
    setCache([scope, next]);
  }
  return assets.filter(Boolean);
}

function mergeThumbnails(finalAssets, interimAssets) {
  const finalArray = Array.isArray(finalAssets) ? finalAssets : [];
  const interimArray = Array.isArray(interimAssets) ? interimAssets : [];
  if (interimArray.length === 0) return finalArray;
  if (finalArray.length === 0) return interimArray;
  // Dedupe by id; finals supersede interims.
  const finalIds = new Set(finalArray.map((asset) => asset?.id).filter(Boolean));
  const finalSlots = new Set(finalArray.map(assetBatchIndex));
  const survivingInterim = interimArray.filter((asset) => !finalIds.has(asset?.id) &&
    !finalSlots.has(asset.batchIndex));
  return [...finalArray, ...survivingInterim];
}

function ThumbnailGrid({ assets, variant, onThumbnailClick, isRunning, expectedCount }) {
  const items = Array.isArray(assets) ? assets : [];
  const cellClass = variant === "small-row" ? "worker-progress-card__thumb-cell small" : "worker-progress-card__thumb-cell";
  const skeletonCount = Math.max(0, (expectedCount ?? 0) - items.length);
  const showSkeletons = isRunning && skeletonCount > 0;
  if (items.length === 0 && !showSkeletons) {
    return null;
  }
  return (
    <div
      className={`worker-progress-card__thumbnails worker-progress-card__thumbnails--${variant}`}
      role="group"
      aria-label="Job output"
    >
      {items.map((asset, index) => {
        // The "supports live preview, no frame yet" placeholder (sc-16965) occupies a real interim
        // cell so the slot does not jump when the first frame lands — it has no media to render, so
        // it short-circuits the asset path entirely rather than handing AssetThumbnail a urlless
        // asset.
        if (asset.__previewPlaceholder === true) {
          return (
            <span
              key={asset.id ?? `preview-placeholder-${index}`}
              className={`${cellClass} interim preview-pending`}
              data-testid="live-preview-placeholder"
              title="Waiting for the first live preview frame"
            >
              <span className="worker-progress-card__preview-pending-media" aria-hidden="true" />
              <small className="worker-progress-card__thumb-label">Preview starting…</small>
            </span>
          );
        }
        const interactive = !!onThumbnailClick && !asset.__interim;
        const inner = (
          <>
            <AssetThumbnail asset={asset} className="worker-progress-card__thumb-media" />
            <LikenessBadge asset={asset} />
            <AudioTrackBadge asset={asset} />
          </>
        );
        const label = asset.displayName && variant === "image-grid" ? (
          <small className="worker-progress-card__thumb-label">{asset.displayName}</small>
        ) : null;
        const key = asset.id ?? `interim-${index}`;
        const isInterim = asset.__interim === true;
        // Discarded (trashed-but-not-purged) assets stay in the catalog, so the
        // resolved record carries the live status. Dim them so they read as
        // "set aside" without hiding what the run produced.
        const isDiscarded = asset.status?.trashed === true;
        const cellClasses = `${cellClass}${isInterim ? " interim" : ""}${isDiscarded ? " discarded" : ""}`;
        return interactive ? (
          <button
            key={key}
            className={cellClasses}
            type="button"
            onClick={() => onThumbnailClick(asset)}
            aria-label={`${asset.displayName ?? "Open asset"}${isDiscarded ? " (discarded)" : ""}`}
          >
            {inner}
            {label}
          </button>
        ) : (
          <span key={key} className={cellClasses}>
            {inner}
            {label}
          </span>
        );
      })}
      {showSkeletons
        ? Array.from({ length: skeletonCount }, (_, i) => (
            <span key={`skel-${i}`} className={`${cellClass} skeleton`} aria-hidden="true" />
          ))
        : null}
    </div>
  );
}

function ThumbnailGroups({ groups, variant, onThumbnailClick }) {
  const sections = Array.isArray(groups) ? groups.filter((group) => Array.isArray(group?.assets) && group.assets.length) : [];
  if (!sections.length) {
    return null;
  }
  return (
    <div className="worker-progress-card__thumbnail-groups" role="group" aria-label="Job output samples">
      {sections.map((group, index) => (
        <section
          className="worker-progress-card__thumbnail-group"
          key={group.id ?? `${group.label ?? "sample"}-${index}`}
        >
          {group.label ? (
            <div className="worker-progress-card__thumbnail-group-label">{group.label}</div>
          ) : null}
          <ThumbnailGrid
            assets={group.assets}
            variant={variant}
            onThumbnailClick={onThumbnailClick}
            isRunning={false}
            expectedCount={0}
          />
        </section>
      ))}
    </div>
  );
}

function VideoThumbnail({ assets, onThumbnailClick }) {
  useMediaTicket();
  const asset = Array.isArray(assets) ? assets[0] : null;
  if (!asset) {
    return (
      <div
        className="worker-progress-card__thumbnails worker-progress-card__thumbnails--video-player empty"
        role="group"
        aria-label="Video output pending"
      >
        <span className="worker-progress-card__video-placeholder">Rendering…</span>
      </div>
    );
  }
  // While encoding, the asset may have a poster but no playable src yet; the
  // AssetMedia component handles both cases. Click-through opens the modal.
  const interactive = !!onThumbnailClick;
  const src = assetUrl(asset);
  const poster = posterUrl(asset);
  return (
    <div
      className="worker-progress-card__thumbnails worker-progress-card__thumbnails--video-player"
      role="group"
      aria-label="Job output"
      onContextMenu={suppressThumbnailContextMenu}
    >
      {src ? (
        <>
          <AssetMedia asset={asset} className="worker-progress-card__video" />
          {/* sc-19577 — the queue card is where a just-finished render is first seen, and for the
              joint audio+video family it is where "did this one come out with sound?" is asked. */}
          <AudioTrackBadge asset={asset} />
        </>
      ) : poster ? (
        <img alt="" className="worker-progress-card__video" src={poster} />
      ) : (
        <span className="worker-progress-card__video-placeholder">Rendering…</span>
      )}
      {interactive ? (
        <button
          type="button"
          className="worker-progress-card__video-open"
          onClick={() => onThumbnailClick(asset)}
        >
          Open
        </button>
      ) : null}
    </div>
  );
}

// Declared clip length (seconds) from the asset's audio file block (duration +
// sampleRate + channels, epic 13400 A5). Used to seed/label the transport before
// the live <audio> element reports its own metadata duration, and as the fallback
// when it never loads. `file.duration` is already in seconds (same convention the
// video lane uses — see assetPanels' Duration row).
export function audioAssetDurationSeconds(asset) {
  const declared = Number(asset?.file?.duration);
  return Number.isFinite(declared) && declared > 0 ? declared : 0;
}

const PlayGlyph = (
  <svg viewBox="0 0 24 24" aria-hidden="true" focusable="false">
    <path d="M8 5v14l11-7z" />
  </svg>
);
const PauseGlyph = (
  <svg viewBox="0 0 24 24" aria-hidden="true" focusable="false">
    <path d="M7 5h4v14H7zM13 5h4v14h-4z" />
  </svg>
);

// Real audio transport (epic 13400 A5, sc-13405): drives an actual <audio>
// element (rendered by AssetMedia with native controls OFF and a ref) so the
// custom play/pause + scrubber genuinely play and seek the clip. The total
// duration prefers the element's reported metadata duration once loaded, falling
// back to the asset's declared `file.duration`. All theme tokens — reads
// correctly in light and dark with no hardcoded colors.
function AudioTransport({ asset }) {
  const audioRef = React.useRef(null);
  const src = assetUrl(asset);
  const declared = audioAssetDurationSeconds(asset);
  const [isPlaying, setIsPlaying] = useState(false);
  const [currentTime, setCurrentTime] = useState(0);
  const [duration, setDuration] = useState(declared);

  // A new source (or a fresh media ticket) resets the transport to the start and
  // re-seeds the declared duration until the element reports its own.
  useEffect(() => {
    setIsPlaying(false);
    setCurrentTime(0);
    setDuration(declared);
  }, [src, declared]);

  const seekMax = duration > 0 ? duration : 0;

  const toggle = () => {
    const el = audioRef.current;
    if (isPlaying) {
      el?.pause?.();
      setIsPlaying(false);
    } else {
      // play() may reject (autoplay policy) or be unimplemented (jsdom); the
      // onPlay/onPause events keep state authoritative in a real browser.
      try {
        const played = el?.play?.();
        if (played && typeof played.catch === "function") {
          played.catch(() => setIsPlaying(false));
        }
      } catch {
        /* ignore — state falls back to the media events */
      }
      setIsPlaying(true);
    }
  };

  const onSeek = (event) => {
    const next = Number(event.target.value);
    setCurrentTime(next);
    const el = audioRef.current;
    if (el) {
      el.currentTime = next;
    }
  };

  return (
    <div className="worker-progress-card__audio">
      <AssetMedia
        asset={asset}
        ref={audioRef}
        controls={false}
        className="worker-progress-card__audio-el"
        onLoadedMetadata={(event) => {
          const real = Number(event.currentTarget?.duration);
          if (Number.isFinite(real) && real > 0) {
            setDuration(real);
          }
        }}
        onTimeUpdate={(event) => setCurrentTime(Number(event.currentTarget?.currentTime) || 0)}
        onPlay={() => setIsPlaying(true)}
        onPause={() => setIsPlaying(false)}
        onEnded={() => {
          setIsPlaying(false);
          setCurrentTime(0);
        }}
      />
      <button
        type="button"
        className="worker-progress-card__audio-play"
        aria-label={isPlaying ? "Pause" : "Play"}
        aria-pressed={isPlaying}
        onClick={toggle}
      >
        {isPlaying ? PauseGlyph : PlayGlyph}
      </button>
      <input
        type="range"
        className="worker-progress-card__audio-scrubber"
        min={0}
        max={seekMax}
        step="0.01"
        value={Math.min(currentTime, seekMax)}
        onChange={onSeek}
        aria-label="Seek"
        aria-valuetext={`${formatClock(currentTime)} of ${formatClock(duration)}`}
        disabled={seekMax === 0}
      />
      <span className="worker-progress-card__audio-time">
        <span className="worker-progress-card__audio-time-current">{formatClock(currentTime)}</span>
        <span aria-hidden="true"> / </span>
        <span className="worker-progress-card__audio-time-total">{formatClock(duration)}</span>
      </span>
    </div>
  );
}

function AudioThumbnail({ assets, onThumbnailClick }) {
  const asset = Array.isArray(assets) ? assets[0] : null;
  const src = asset ? assetUrl(asset) : "";
  if (!asset || !src) {
    return (
      <div
        className="worker-progress-card__thumbnails worker-progress-card__thumbnails--audio-player empty"
        role="group"
        aria-label="Audio output pending"
      >
        <span className="worker-progress-card__audio-placeholder">Generating…</span>
      </div>
    );
  }
  const interactive = !!onThumbnailClick;
  return (
    <div
      className="worker-progress-card__thumbnails worker-progress-card__thumbnails--audio-player"
      role="group"
      aria-label="Job output"
      onContextMenu={suppressThumbnailContextMenu}
    >
      <AudioTransport asset={asset} />
      {interactive ? (
        <button
          type="button"
          className="worker-progress-card__audio-open"
          onClick={() => onThumbnailClick(asset)}
        >
          Open
        </button>
      ) : null}
    </div>
  );
}

function ThumbnailsRegion({ variant, finalAssets, interimAssets, thumbnailGroups, onThumbnailClick, isRunning, expectedCount }) {
  if (variant === "hidden") return null;
  if (!THUMBNAIL_VARIANTS.has(variant)) return null;
  if (variant === "video-player") {
    return <VideoThumbnail assets={finalAssets} onThumbnailClick={onThumbnailClick} />;
  }
  if (variant === "audio-player") {
    return <AudioThumbnail assets={finalAssets} onThumbnailClick={onThumbnailClick} />;
  }
  if (Array.isArray(thumbnailGroups) && thumbnailGroups.some((group) => Array.isArray(group?.assets) && group.assets.length)) {
    return <ThumbnailGroups groups={thumbnailGroups} variant={variant} onThumbnailClick={onThumbnailClick} />;
  }
  const merged = mergeThumbnails(finalAssets, interimAssets);
  return (
    <ThumbnailGrid
      assets={merged}
      variant={variant}
      onThumbnailClick={onThumbnailClick}
      isRunning={isRunning}
      expectedCount={expectedCount}
    />
  );
}

export function WorkerProgressCard({
  job,
  onCancel,
  onClear,
  onRetry,
  onFreshRetry,
  onDuplicate,
  onContinueTraining,
  onOpenQueue,
  // Screen-specific actions appended after the card's own (Training Studio's saved-run removal).
  extraActions = null,
  hideOpenQueue = false,
  allowTitleExpansion = false,
  className,
  thumbnailsVariant = "hidden",
  thumbnailAssets,
  thumbnailGroups,
  interimThumbnailAssets,
  expectedThumbnailCount,
  onThumbnailClick,
}) {
  const [titleExpanded, setTitleExpanded] = useState(false);
  const [duplicateComputePolicy, setDuplicateComputePolicy] = useState("");
  const { workersById, visibleWorkers } = useAppLive();
  // Catalog read (sc-16965). `models` is a low-churn static field, so reading it through
  // useAppStatic() does not add a job/worker-tick subscription this card did not already have.
  // Absent (a card rendered outside the app shell, or before the catalog loads) → no model → the
  // preview state resolves to "unknown" and the card renders exactly as it did before this story.
  const { models } = useAppStatic();
  const worker = useMemo(() => {
    if (job.workerId && workersById?.get) {
      const direct = workersById.get(job.workerId);
      if (direct) return direct;
    }
    return findWorkerForJob(job, visibleWorkers ?? []);
  }, [job, workersById, visibleWorkers]);

  // Architecture pill prefers the job's reported `backend` (the actual runtime
  // — mlx vs mps vs cuda) when present; falls back to a heuristic on the
  // worker's gpuName for legacy / pre-backend snapshots. This lets an MLX
  // adapter run show "mlx" while a Diffusers-on-MPS run on the same worker
  // shows "mps".
  const hardware = useMemo(() => {
    const derived = deriveWorkerHardware(worker);
    if (job.backend) {
      return { ...derived, architecture: job.backend };
    }
    return derived;
  }, [worker, job.backend]);
  const meters = useMemo(() => pickMeters(job, worker), [job, worker]);
  const elapsedSeconds = useLiveJobElapsedSeconds(job);

  // Live denoise preview state (sc-16965, epic 16948). Engine-KEYED: the same model id can preview
  // on one backend and not the other, so the answer is looked up under the backend of the worker
  // that actually claimed this job. Exposed as `data-preview-state` so the three states the story
  // exists to separate — "does not support", "supports but no frame yet", "showing a frame" — are
  // distinguishable in the DOM and to CSS, not only by whether a cell happens to be present.
  const previewState = useMemo(() => {
    const backend = previewBackendForWorker(worker, job);
    return livePreviewState(job, modelForJob(job, models), backend);
  }, [job, worker, models]);
  // The placeholder shares the interim-thumbnail seam with the real frame, so it lands in the same
  // grid cell the frame will occupy. Exactly one of the two is ever non-empty: `livePreviewState`
  // returns "live" the moment a frame exists and "pending" only when one does not.
  const previewAssets = useRetainedPreviewAssets(job);
  const derivedInterimAssets = previewAssets.length ? previewAssets : livePreviewPlaceholderAssets(previewState);

  const isTerminal = terminalStatuses.has(job.status);
  const attempts = job.attempts ?? 1;
  const isModelDownload = job.type === "model_download";
  const canCancel = onCancel && !isTerminal && !job.cancelRequested;
  // Per-card "×" dismiss (sc-12231, issue #1556): only offered by the Queue, and
  // only on a terminal job — clearing an in-flight job would resurrect it on the
  // next SSE tick (cancel it instead).
  const canClear = !!onClear && isTerminal;
  const canRetryBase = actionStatuses.has(job.status) && attempts < MAX_ATTEMPTS;
  const canRetry = onRetry && canRetryBase && !isModelDownload;
  // sc-25785: a training retry either resumes from the checkpoint the API recorded when the run
  // stopped, or explicitly restarts from step 0 (a bare retry would inherit a resumed plan's flag).
  const isTraining = job.type === "lora_train" || job.type === "control_training";
  const isMossTraining = isTraining && job.payload?.plan?.target?.kernel === "moss_image_lora";
  const trainingSeed = job.payload?.plan?.config?.seed;
  const resumeStep = job.result?.resumeCheckpointStep;
  const canResumeTraining = canRetry && isTraining && job.status !== "completed" && Number.isInteger(resumeStep);
  const canResumeDownload = onRetry && canRetryBase && isModelDownload && job.status !== "completed";
  const canFreshDownload =
    onFreshRetry &&
    canRetryBase &&
    isModelDownload &&
    job.status !== "completed" &&
    (attempts > 1 || ["resume", "fresh"].includes(job.payload?.downloadAction));
  const canDuplicate = onDuplicate && canRetryBase && !isModelDownload;
  const legacyYue2Duplicate = canDuplicate && job.payload?.model === "yue2" &&
    job.payload?.yue2?.kind !== "transcribe" && !job.payload?.yue2?.computePolicy;
  const showOpenQueue = !!onOpenQueue && !hideOpenQueue;

  const chipLabel = getJobTypeChip(job.type);
  const title = deriveJobTitle(job, models);
  const fullTitle = allowTitleExpansion ? deriveFullJobTitle(job, models) : title;
  const canExpandTitle = allowTitleExpansion && fullTitle !== title;
  const displayedTitle = titleExpanded && canExpandTitle ? fullTitle : title;
  const idShort = shortJobId(job.id);
  const memoryWarningText = formatMemoryWarning(job.memoryWarning);

  return (
    <article
      className={`worker-progress-card ${job.status}${className ? ` ${className}` : ""}`}
      data-preview-state={previewState}
    >
      <header className="worker-progress-card__header">
        <span className={`worker-progress-card__type chip-${chipModifier(job.type)}`}>{chipLabel}</span>
        <div className="worker-progress-card__header-right">
          <StatusBadge status={job.status} />
          {canClear ? (
            <button
              className="worker-progress-card__dismiss"
              onClick={() => onClear(job)}
              type="button"
              aria-label="Clear this job from the queue"
              title="Clear from queue"
            >
              ×
            </button>
          ) : null}
        </div>
      </header>
      <div className="worker-progress-card__title-row">
        <div className="worker-progress-card__title-content">
          <h3
            className={`worker-progress-card__title${titleExpanded && canExpandTitle ? " expanded" : ""}`}
            title={fullTitle}
          >
            {displayedTitle}
          </h3>
          {canExpandTitle ? (
            <button
              aria-expanded={titleExpanded}
              className="worker-progress-card__title-toggle"
              onClick={() => setTitleExpanded((expanded) => !expanded)}
              type="button"
            >
              {titleExpanded ? "Show less" : "Show full prompt"}
            </button>
          ) : null}
        </div>
        <code className="worker-progress-card__id" title={job.id}>{idShort}</code>
      </div>
      {/* Licence-required attribution (sc-17227 §IV.2, sc-17161). The queue is a generation
          surface — it is what the user watches while the model runs — and `job.payload.model` is
          only an id, so the string is resolved from the catalog entry rather than stored on the
          job. `modelForJob` returns null for a job whose model is not in the catalog, and a model
          that declares no attribution renders nothing. */}
      <ModelAttribution model={modelForJob(job, models)} />
      <div className="worker-progress-card__hardware">
        <HardwarePills {...hardware} />
        {hardware.device === "GPU" ? (
          <div className="worker-progress-card__meters" data-meter-source={meters.source}>
            <MeterBar label="Mem:" value={meters.memUsedPct} />
            <MeterBar label="Load:" value={meters.loadPct} />
          </div>
        ) : null}
      </div>
      <div className="worker-progress-card__status-row">
        <span className="worker-progress-card__status-stage">
          <small>Stage:</small>
          <strong>{defaultChipLabel(job.stage ?? job.status)}</strong>
        </span>
        {job.message ? (
          <span className="worker-progress-card__status-message" title={job.message}>
            {job.message}
          </span>
        ) : (
          <span aria-hidden="true" />
        )}
        <span className="worker-progress-card__status-right">
          {attempts > 1 || actionStatuses.has(job.status) ? (
            <span className="worker-progress-card__status-attempt">
              <small>Attempt:</small>
              <strong>{attempts}/{MAX_ATTEMPTS}</strong>
            </span>
          ) : null}
          <span>
            <small>Elapsed:</small>
            <strong>{formatSeconds(elapsedSeconds)}</strong>
          </span>
        </span>
      </div>
      <ProgressBar status={job.status} progress={job.progress} />
      {isMossTraining ? (
        <p className="worker-progress-card__message" aria-label="Persisted MOSS training seed">
          Training seed: {Number.isSafeInteger(trainingSeed) && trainingSeed >= 0
            ? String(trainingSeed)
            : trainingSeed == null
              ? "Unavailable in this job's persisted plan"
              : !Number.isInteger(trainingSeed) || trainingSeed < 0
                ? "Invalid seed in this persisted plan"
                : "Exact seed is outside this browser's integer range; inspect the persisted plan via the API"}
        </p>
      ) : null}
      {memoryWarningText ? (
        <p
          className="worker-progress-card__message warning"
          data-memory-warning-phase={job.memoryWarning?.phase ?? ""}
          role="status"
        >
          {memoryWarningText}
        </p>
      ) : null}
      {job.error ? (
        <p className="worker-progress-card__message error">{job.error}</p>
      ) : null}
      {job.error && job.result?.admissionRefusal ? (
        <React.Suspense fallback={null}>
          <MemoryRefusalHelp className="worker-progress-card__help" job={job} />
        </React.Suspense>
      ) : null}
      {/* sc-25908: which prompt path the render ran (cached / prefill) for a provider that prices
          a prefix KV cache; renders nothing for every other job. */}
      {Array.isArray(job.result?.prefixKvCache) && job.result.prefixKvCache.length > 0 ? (
        <PrefixKvCacheDetailBoundary job={job} />
      ) : null}
      <div className="worker-progress-card__actions">
        {canCancel ? (
          <button
            className="secondary-action danger"
            disabled={job.cancelRequested}
            onClick={() => onCancel(job)}
            type="button"
          >
            {job.cancelRequested ? "Canceling…" : "Cancel"}
          </button>
        ) : null}
        {canResumeDownload ? (
          <button
            className="secondary-action"
            onClick={() => onRetry(job, { payloadChanges: { downloadAction: "resume" } })}
            type="button"
          >
            Resume Download
          </button>
        ) : null}
        {canFreshDownload ? (
          <button
            className="secondary-action"
            onClick={() => onFreshRetry(job, { payloadChanges: { downloadAction: "fresh" } })}
            type="button"
          >
            Retry Download
          </button>
        ) : null}
        {canResumeTraining ? (
          <button className="secondary-action" onClick={() => onRetry(job, { resume: true })} type="button">
            Resume from step {resumeStep}
          </button>
        ) : null}
        {onContinueTraining && canContinueTraining(job) ? (
          <ContinueTrainingAction key={job.id} job={job} onContinue={onContinueTraining} />
        ) : null}
        {canRetry ? (
          <button
            className="secondary-action"
            onClick={() => (isTraining ? onRetry(job, { resume: false }) : onRetry(job))}
            type="button"
          >
            {isTraining ? "Restart from step 0" : "Retry"}
          </button>
        ) : null}
        {canDuplicate ? (
          <>
            {legacyYue2Duplicate ? (
              <label>
                Compute precision for duplicate
                <select
                  aria-label="Compute precision for duplicate"
                  onChange={(event) => setDuplicateComputePolicy(event.target.value)}
                  value={duplicateComputePolicy}
                >
                  <option value="">Choose precision</option>
                  <option value="auto">Auto</option>
                  <option value="bf16">BF16</option>
                  <option value="fp32">FP32</option>
                </select>
              </label>
            ) : null}
            <button
              className="secondary-action"
              disabled={legacyYue2Duplicate && !duplicateComputePolicy}
              onClick={() => onDuplicate(job, legacyYue2Duplicate ? duplicateComputePolicy : undefined)}
              type="button"
            >Duplicate</button>
          </>
        ) : null}
        {showOpenQueue ? (
          <button className="secondary-action" onClick={() => onOpenQueue(job)} type="button">View in Queue</button>
        ) : null}
        {/* Keep caller-supplied keys separate from the card's own action keys. */}
        <React.Fragment>{extraActions}</React.Fragment>
      </div>
      {typeof job.payload?.continuation?.sourceJobId === "string" && Number.isInteger(job.payload.continuation.initialStep) ? (
        <p className="worker-progress-card__continuation">
          Continues run <code>{job.payload.continuation.sourceJobId}</code> from step {job.payload.continuation.initialStep}.
          {" "}Original LoRA preserved.
        </p>
      ) : null}
      {thumbnailAssets?.[0]?.recipe?.rawAdapterSettings?.vedaExecution ? (
        <AssetVedaOutcome asset={thumbnailAssets[0]} />
      ) : (
        <VedaOutcome raw={job?.result?.assetWrites?.[0]?.rawAdapterSettings} />
      )}
      <ThumbnailsRegion
        variant={thumbnailsVariant}
        finalAssets={thumbnailAssets}
        thumbnailGroups={thumbnailGroups}
        interimAssets={interimThumbnailAssets ?? derivedInterimAssets}
        onThumbnailClick={onThumbnailClick}
        isRunning={!isTerminal}
        expectedCount={expectedThumbnailCount}
      />
    </article>
  );
}
