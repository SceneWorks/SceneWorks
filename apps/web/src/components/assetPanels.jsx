import { portableFeedbackBlocks, portableFeedbackStatus } from "../portableFeedbackState.js";
import { useMediaTicket } from "../hooks/useMediaTicket.js";
import { mediaResponse } from "../api/media.js";
import { AssetVedaOutcome } from "./VedaOutcome.jsx";
import React from "react";
import { getMediaTicket, isAbortError, subscribeMediaTicket } from "../api.js";
import { appConfirm } from "../appConfirm.jsx";
import { assetMatchesCharacter } from "../characterMembership.js";
import { normalizeTagInput } from "../assetTags.js";
import { assetCanCarryWorkflow, saveAssetAs, revealAsset } from "../assetActions.js";
import { assetSeed } from "../assetSeed.js";
import { SAVE_WITHOUT_WORKFLOW_LABEL } from "../workflowEmbedPreferences.js";
import { isDesktop, isPageFullscreen, setViewerFullscreen } from "../runtime.js";
import { usePreviewArrowNavigation } from "../hooks/usePreviewArrowNavigation.js";
import { usePreviewImageVariant } from "../hooks/usePreviewImageVariant.js";
import { useImageAiAnalysis } from "../hooks/useImageAiAnalysis.js";
import { lazyInteraction, trackedLazy } from "./LazyScreen.jsx";

// Modal-only dialog; keep out of eager studio route chunks.
const ImageAiAnalysisDialog = trackedLazy(() => import("./ImageAiAnalysisDialog.jsx"), "ImageAiAnalysisDialog");
import {
  AssetMedia,
  AssetThumbnail,
  assetCanRenderAsAudio,
  assetCanRenderAsImage,
  assetCanRenderAsVideo,
  assetUrl,
  isVectorAsset,
  suppressThumbnailContextMenu,
} from "./assetMedia.jsx";
import {
  AudioClock,
  AudioPlayButton,
  AudioWaveform,
  LoadedAudioElement,
  WAVEFORM_BARS,
  useAudioTakePlayer,
} from "./audioTakeParts.jsx";
import { audioAssetDurationSeconds } from "./WorkerProgressCard.jsx";
import { audioAssetMetaLine, audioAssetRunGroups, formatClock } from "../audioTakes.js";
import { DocumentView } from "./DocumentView.jsx";
import { Icon } from "./Icons.jsx";
import { LikenessBadge } from "./LikenessBadge.jsx";
import { AudioTrackBadge, assetHasAudioTrack } from "./AudioTrackBadge.jsx";
import { ModelAttribution } from "./ModelAttribution.jsx";
import { usePortableFeedback } from "../hooks/usePortableFeedback.js";
import { ValidationSummary } from "../validation/Validation.jsx";
import { issue } from "../validation/issues.js";
import { Modal } from "./Modal.jsx";
import { assetImportedWorkflow } from "../embeddedWorkflow.js";
import { depthAssetDetails, isDepthAsset } from "../depthJobs.js";

export { assetSeed } from "../assetSeed.js";

// SW-6132: only an asset whose job opted in to lossy attention carries a receipt, so the note is a
// lazy chunk fetched for those assets alone (never part of the initial bundle).
const LazyAttentionExecutionNote = trackedLazy(() => import("./AttentionExecutionNote.jsx"));
function AttentionExecutionNote({ asset }) {
  if (!asset?.recipe?.rawAdapterSettings?.attentionExecution) return null;
  return (
    <React.Suspense fallback={null}>
      <LazyAttentionExecutionNote asset={asset} />
    </React.Suspense>
  );
}

// SW-7367, SW-7368: the RefMods and composition an image or video was rendered with, fetched only for
// assets that record either.
const LazyRefModsUsed = trackedLazy(() => import("./RefModsUsed.jsx"));
function RefModsUsed({ asset }) {
  const { refModIds, refModComposition } = asset?.recipe?.normalizedSettings ?? {};
  if (!refModIds?.length && !refModComposition) return null;
  return (
    <React.Suspense fallback={null}>
      <LazyRefModsUsed asset={asset} />
    </React.Suspense>
  );
}

// Zoom/pan model for the fullscreen image preview (sc-8728). Mirrors the Image
// Editor canvas convention (`view = { scale, x, y }`, ImageEditor.jsx): `scale`
// multiplies the image and `x`/`y` translate its top-left corner within the
// stage, applied as `translate(x, y) scale(scale)` with `transform-origin: 0 0`.
// `scale === 1` is fit-to-view here (the <img> is already sized to contain the
// stage at 100% width), so fit resets to the identity view.
export const PREVIEW_MIN_SCALE = 1;
export const PREVIEW_MAX_SCALE = 8;
export const PREVIEW_ZOOM_STEP = 1.2;
export const PREVIEW_FIT_VIEW = { scale: 1, x: 0, y: 0 };

const clampScale = (value) => Math.min(PREVIEW_MAX_SCALE, Math.max(PREVIEW_MIN_SCALE, value));

// Cursor-anchored zoom: keep the image point under `pointer` (stage-relative px)
// stationary while multiplying the scale by `factor`. Pure so the anchoring math
// is unit-testable in isolation; mirrors ImageEditor's handleWheel/zoomAtCenter.
export function zoomView(view, pointer, factor) {
  const oldScale = view.scale;
  const newScale = clampScale(oldScale * factor);
  if (newScale === oldScale) {
    return view;
  }
  const imagePoint = { x: (pointer.x - view.x) / oldScale, y: (pointer.y - view.y) / oldScale };
  return {
    scale: newScale,
    x: pointer.x - imagePoint.x * newScale,
    y: pointer.y - imagePoint.y * newScale,
  };
}

// Clamp the pan offset so the (scaled) image can't be dragged fully off the
// stage: at scale 1 it stays centered (offset 0); when zoomed the visible edge
// can travel to the stage edge but no further. Pure for testing.
export function clampPan(view, stageWidth, stageHeight) {
  const scaledW = stageWidth * view.scale;
  const scaledH = stageHeight * view.scale;
  const minX = Math.min(0, stageWidth - scaledW);
  const minY = Math.min(0, stageHeight - scaledH);
  return {
    scale: view.scale,
    x: Math.min(0, Math.max(minX, view.x)),
    y: Math.min(0, Math.max(minY, view.y)),
  };
}

// One zoomable/pannable image. The view is owned by the caller, so the compare panes can
// share a single one: a wheel or drag on either pane moves both. Remounting with the
// element keeps the native wheel listener on the live node (sc-21905).
//
// `uniformFit` scales the image to fill its viewport whatever its pixel size. The shared
// view is in viewport pixels, so without it an original and an edit of different
// resolutions would fit at different sizes and the same view would show different places.
const PreviewZoomViewport = React.forwardRef(function PreviewZoomViewport({ asset, view, setView, uniformFit = false }, ref) {
  const nodeRef = React.useRef(null);
  React.useImperativeHandle(ref, () => nodeRef.current, []);
  const dragRef = React.useRef(null);
  const [imageRatio, setImageRatio] = React.useState(null);

  // Wheel-to-zoom anchored at the cursor. Native (non-passive) listener so we can
  // preventDefault the page scroll; React's onWheel is passive in some browsers.
  React.useEffect(() => {
    const node = nodeRef.current;
    const onWheel = (event) => {
      event.preventDefault();
      const rect = node.getBoundingClientRect();
      const pointer = { x: event.clientX - rect.left, y: event.clientY - rect.top };
      const factor = event.deltaY > 0 ? 1 / PREVIEW_ZOOM_STEP : PREVIEW_ZOOM_STEP;
      setView((current) => clampPan(zoomView(current, pointer, factor), rect.width, rect.height));
    };
    node.addEventListener("wheel", onWheel, { passive: false });
    return () => node.removeEventListener("wheel", onWheel);
  }, [setView]);

  const onPointerDown = (event) => {
    if (view.scale <= PREVIEW_MIN_SCALE) {
      return; // no pan at fit scale
    }
    dragRef.current = { startX: event.clientX, startY: event.clientY, originX: view.x, originY: view.y };
    event.currentTarget.setPointerCapture?.(event.pointerId);
  };

  const onPointerMove = (event) => {
    const drag = dragRef.current;
    if (!drag) {
      return;
    }
    const { width, height } = event.currentTarget.getBoundingClientRect();
    const next = { scale: view.scale, x: drag.originX + (event.clientX - drag.startX), y: drag.originY + (event.clientY - drag.startY) };
    setView(clampPan(next, width, height));
  };

  const endDrag = (event) => {
    if (dragRef.current) {
      dragRef.current = null;
      event.currentTarget?.releasePointerCapture?.(event.pointerId);
    }
  };

  // `load` does not bubble, so catch the <img>'s in the capture phase.
  const onLoadCapture = (event) => {
    const { naturalWidth, naturalHeight } = event.target;
    setImageRatio(naturalWidth && naturalHeight ? naturalWidth / naturalHeight : null);
  };

  const fitted = uniformFit && imageRatio;
  return (
    <div
      className={`preview-zoom-viewport${view.scale > PREVIEW_MIN_SCALE ? " zoomed" : ""}`}
      onPointerDown={onPointerDown}
      onPointerMove={onPointerMove}
      onPointerUp={endDrag}
      onPointerCancel={endDrag}
      ref={nodeRef}
    >
      <div
        className={`preview-zoom-inner${fitted ? " uniform-fit" : ""}`}
        onLoadCapture={uniformFit ? onLoadCapture : undefined}
        style={{
          transform: `translate(${view.x}px, ${view.y}px) scale(${view.scale})`,
          transformOrigin: "0 0",
          ...(fitted ? { "--image-ratio": imageRatio } : {}),
        }}
      >
        <AssetMedia asset={asset} />
      </div>
    </div>
  );
});

// Permanently purge every discarded asset in a single Trashcan view. The caller
// passes only the assets visible in that view, so per-character and per-filter
// trashcans empty their own scope and nothing else. Confirms first through the
// desktop-safe appConfirm (sc-12068) — window.confirm silently no-ops in the Tauri
// WebView. appConfirm still falls back to window.confirm (or proceeds) when no
// ConfirmHost is mounted, preserving the "skip the prompt → proceed" behavior in
// headless/test contexts. With `purgeAssets` the whole scope goes through batch
// requests (one OS-trash call per chunk instead of per item); without it, `purgeAsset`
// runs per item, stopping when it reports failure/cancellation with false. Progress
// is reported against the original scope either way.
export async function emptyTrash(trashedAssets, { purgeAsset, purgeAssets } = {}, onProgress = () => {}) {
  const items = (trashedAssets ?? []).filter((asset) => asset?.status?.trashed);
  if (!items.length || (typeof purgeAssets !== "function" && typeof purgeAsset !== "function")) {
    return;
  }
  const proceed = await appConfirm({
    title: "Empty trash?",
    message: `Move ${items.length} discarded item${items.length === 1 ? "" : "s"} to your computer's Trash? You can recover ${items.length === 1 ? "it" : "them"} there until you empty it. If an item cannot be moved, SceneWorks asks before deleting it permanently.`,
    confirmLabel: "Move to Trash",
    cancelLabel: "Cancel",
    tone: "danger",
  });
  if (!proceed) {
    return;
  }
  onProgress(0, items.length);
  if (typeof purgeAssets === "function") {
    await purgeAssets(items, { onProgress });
    return;
  }
  for (const [index, asset] of items.entries()) {
    // Stop on failure/cancellation so a later success cannot clear its notice.
    if (await purgeAsset(asset) === false) return;
    onProgress(index + 1, items.length);
  }
}

export function EmptyTrashButton({ assets, purgeAsset, purgeAssets }) {
  const runningRef = React.useRef(false);
  const [pending, setPending] = React.useState(false);
  const [progress, setProgress] = React.useState(null);
  const [error, setError] = React.useState("");
  async function handleClick() {
    // Claim synchronously, including while confirmation is open.
    if (runningRef.current) return;
    runningRef.current = true;
    setPending(true);
    setError("");
    try {
      await emptyTrash(assets, { purgeAsset, purgeAssets }, (completed, total) => setProgress({ completed, total }));
    } catch (err) {
      setError(err.message);
    } finally {
      runningRef.current = false;
      setPending(false);
      setProgress(null);
    }
  }
  return (
    <>
      <button
        aria-busy={pending}
        className="danger-action empty-trash-button"
        disabled={pending || !assets?.length || (typeof purgeAsset !== "function" && typeof purgeAssets !== "function")}
        onClick={handleClick}
        type="button"
      >
        {progress ? `Emptying Trash (${progress.completed}/${progress.total})` : `Empty Trash (${assets?.length ?? 0})`}
      </button>
      {error ? <span role="alert">{error}</span> : null}
    </>
  );
}

// Reopens a saved interleaved document: the asset's file points to the segments
// JSON in assets/documents/, fetched here (served like any project file).
function DocumentReader({ asset }) {
  const ticket = useMediaTicket();
  const [unauthorizedTicket, setUnauthorizedTicket] = React.useState(null);
  const [retryGeneration, setRetryGeneration] = React.useState(0);
  React.useEffect(() => {
    if (unauthorizedTicket !== null && unauthorizedTicket !== ticket) {
      setUnauthorizedTicket(null);
      setRetryGeneration((value) => value + 1);
    }
  }, [ticket, unauthorizedTicket]);
  const url = assetUrl(asset);
  const resourceKey = React.useMemo(() => {
    if (!url) return "";
    const parsed = new URL(url, "http://sceneworks.invalid");
    parsed.searchParams.delete("ticket");
    return parsed.href;
  }, [url]);
  const committed = React.useRef({ url, resourceKey, generation: 0 });
  React.useLayoutEffect(() => {
    const previous = committed.current;
    committed.current = {
      url,
      resourceKey,
      generation: previous.generation + (previous.resourceKey === resourceKey ? 0 : 1),
    };
  }, [url, resourceKey]);
  React.useLayoutEffect(() => () => { committed.current.generation += 1; }, []);
  const [segments, setSegments] = React.useState(null);
  const [error, setError] = React.useState("");

  React.useEffect(() => {
    if (!resourceKey) {
      setError("Document file is unavailable.");
      return undefined;
    }
    const controller = new AbortController();
    const { url: initialUrl, generation } = committed.current;
    const ownsRequest = () => !controller.signal.aborted && committed.current.generation === generation;
    let requestTicket = getMediaTicket();
    setUnauthorizedTicket(null);
    setSegments(null);
    setError("");
    const load = async () => {
      let response = await mediaResponse(initialUrl, { signal: controller.signal });
      // Do not restart a live or already completed read solely for rotation.
      // If the old credential expired during this read, retry once with the new one.
      if (response.status === 401 && ownsRequest() && committed.current.url !== initialUrl) {
        requestTicket = getMediaTicket();
        response = await mediaResponse(committed.current.url, { signal: controller.signal });
      }
      if (response.status === 401 && ownsRequest()) setUnauthorizedTicket(requestTicket);
      if (!response.ok) throw new Error(`Request failed (${response.status})`);
      const document = await response.json();
      if (ownsRequest()) setSegments(Array.isArray(document?.segments) ? document.segments : []);
    };
    load().catch((err) => {
      if (ownsRequest() && !isAbortError(err)) setError(String(err?.message ?? err));
    });
    return () => controller.abort();
  }, [resourceKey, retryGeneration]);

  if (error) {
    return <p className="empty-panel error-text">Couldn't load document: {error}</p>;
  }
  if (segments === null) {
    return <p className="empty-panel">Loading document…</p>;
  }
  return <DocumentView projectId={asset.projectId} segments={segments} />;
}

function RatingControl({ asset, updateAssetStatus }) {
  const currentRating = Number(asset.status?.rating) || 0;

  return (
    <div aria-label="Rating" className="rating-control" role="group">
      <span className="rating-label">Rating</span>
      <div className="rating-stars">
        {[1, 2, 3, 4, 5].map((rating) => {
          const active = currentRating >= rating;
          return (
            <button
              aria-label={`Set rating to ${rating} ${rating === 1 ? "star" : "stars"}`}
              aria-pressed={active}
              className={active ? "star-rating-button active" : "star-rating-button"}
              key={rating}
              onClick={() => updateAssetStatus(asset, { rating })}
              title={`${rating} ${rating === 1 ? "star" : "stars"}`}
              type="button"
            >
              <Icon.Star filled={active} size={18} />
            </button>
          );
        })}
      </div>
    </div>
  );
}

function AssetTags({ asset, availableTags = [], updateAssetTags = () => {}, disabled = false }) {
  const [draft, setDraft] = React.useState("");
  const suggestionsId = React.useId();
  const tags = Array.isArray(asset.tags) ? asset.tags : [];
  const suggestions = availableTags.filter((tag) => !tags.includes(tag));

  function submit(event) {
    event.preventDefault();
    if (disabled) return;
    const tag = normalizeTagInput(draft);
    if (!tag || tags.includes(tag)) {
      setDraft("");
      return;
    }
    updateAssetTags(asset, [...tags, tag]);
    setDraft("");
  }

  return (
    <div className="asset-tags">
      <div className="asset-tag-list" aria-label="Asset tags">
        {tags.length ? (
          tags.map((tag) => (
            <span className="asset-tag" key={tag}>
              {tag}
              <button aria-label={`Remove ${tag} tag`} disabled={disabled} onClick={() => updateAssetTags(asset, tags.filter((item) => item !== tag))} type="button">
                Remove
              </button>
            </span>
          ))
        ) : (
          <span className="asset-tag-empty">No tags</span>
        )}
      </div>
      <form className="asset-tag-form" onSubmit={submit}>
        <input
          aria-label="Add asset tag"
          disabled={disabled}
          list={suggestionsId}
          onChange={(event) => setDraft(event.target.value)}
          placeholder="Add tag"
          value={draft}
        />
        <datalist id={suggestionsId}>
          {suggestions.map((tag) => (
            <option key={tag} value={tag} />
          ))}
        </datalist>
        <button disabled={disabled} type="submit">Add</button>
      </form>
    </div>
  );
}

function AssetStatusActions({
  asset,
  deleteAsset,
  purgeAsset,
  updateAssetStatus,
  danger = false,
  children = null,
}) {
  const dangerClass = danger ? "danger-action" : undefined;
  return (
    <>
      <button onClick={() => updateAssetStatus(asset, { favorite: !asset.status?.favorite })} type="button">
        {asset.status?.favorite ? "Unfavorite" : "Favorite"}
      </button>
      <button onClick={() => updateAssetStatus(asset, { rejected: !asset.status?.rejected })} type="button">
        {asset.status?.rejected ? "Restore" : "Reject"}
      </button>
      {children}
      {asset.status?.trashed ? (
        <>
          <button onClick={() => updateAssetStatus(asset, { trashed: false })} type="button">
            Restore
          </button>
          <button className={dangerClass} onClick={() => purgeAsset(asset)} type="button">
            Purge
          </button>
        </>
      ) : (
        <button className={dangerClass} onClick={() => deleteAsset(asset)} type="button">
          Discard
        </button>
      )}
    </>
  );
}

export function assetSupportsCharacterLink(asset) {
  return (
    ["image", "frame", "upload", "video"].includes(asset?.type) ||
    asset?.file?.mimeType?.startsWith("image/") ||
    asset?.file?.mimeType?.startsWith("video/")
  );
}

function CharacterAssetLinker({ asset, characters = [], onMoveToCharacter }) {
  const availableCharacters = React.useMemo(
    () => characters.filter((character) => !character?.archived),
    [characters],
  );
  const [characterId, setCharacterId] = React.useState(availableCharacters[0]?.id ?? "");
  const [message, setMessage] = React.useState("");
  const [moving, setMoving] = React.useState(false);

  React.useEffect(() => {
    setMessage("");
    setMoving(false);
  }, [asset?.id]);

  React.useEffect(() => {
    if (!availableCharacters.some((character) => character.id === characterId)) {
      setCharacterId(availableCharacters[0]?.id ?? "");
    }
  }, [availableCharacters, characterId]);

  if (!assetSupportsCharacterLink(asset) || !availableCharacters.length || typeof onMoveToCharacter !== "function") {
    return null;
  }

  const selectedCharacter = availableCharacters.find((character) => character.id === characterId) ?? null;
  const alreadyLinked = assetMatchesCharacter(asset, selectedCharacter?.id, selectedCharacter);

  async function submit(event) {
    event.preventDefault();
    if (!selectedCharacter || alreadyLinked || moving) {
      return;
    }
    setMoving(true);
    setMessage("");
    try {
      await onMoveToCharacter(asset, selectedCharacter.id);
      setMessage(`Moved to ${selectedCharacter.name}'s assets.`);
    } catch (err) {
      setMessage(err?.message ?? "Could not move this asset to the character.");
    } finally {
      setMoving(false);
    }
  }

  return (
    <form className="character-asset-linker" onSubmit={submit}>
      <label>
        Character
        <select aria-label="Target character" onChange={(event) => setCharacterId(event.target.value)} value={characterId}>
          {availableCharacters.map((character) => (
            <option key={character.id} value={character.id}>
              {character.name}
            </option>
          ))}
        </select>
      </label>
      <button
        disabled={!selectedCharacter || alreadyLinked || moving}
        title={alreadyLinked ? "Already in this character's assets" : undefined}
        type="submit"
      >
        {moving ? "Moving..." : alreadyLinked ? "Already added" : "Move to Character"}
      </button>
      {message ? <p aria-live="polite">{message}</p> : null}
    </form>
  );
}

// `onToggleSelect` (sc-6112) opts the grid into multi-select: each tile gets a
// checkbox (a sibling of the tile button, so no interactive element nests inside the
// button) toggling membership in `selectedIds`. The tile-body click still drives the
// single-select detail flow unchanged, so the default Library behavior is preserved.
//
// Perf (sc-11224 / F-032): grid tiles render `AssetThumbnail` (the poster/JPEG path),
// NOT the full-resolution `AssetMedia`, so a few-hundred-asset project no longer decodes
// hundreds of originals or mounts a `<video preload="metadata">` per clip on every visit.
// Each grid cell also carries the `asset-tile-windowed` class, which applies
// `content-visibility: auto` (styles.css) so off-screen tiles skip layout/paint/decode
// until scrolled near — a dependency-free windowing (react-window is not a dep). Clicking
// a tile still opens the full asset via the detail/preview flow; the thumbnail only
// changes what the grid paints, not what selection/open resolve to. Applies to every grid
// that shares this component (Library, Pose Library, character-asset views).
// Audio grid cell (sc-14391). `AssetThumbnail` has no poster path for audio, so an audio
// asset used to paint an empty tile with only its name — invisible as a media type and
// unplayable without opening it. It now draws the same waveform the studios use, over a bar
// carrying a play button and the clip length.
//
// The cell can't be a <button> like the others: a play control inside it would nest
// interactive elements. So the audio branch is a <div> whose body is an absolutely
// positioned button (select on click, preview on double-click — identical semantics to the
// standard tile), with the play bar layered above it. Non-audio tiles are untouched.
// The detail pane's audio stage (sc-14391): mode chip + waveform + transport, the same
// vocabulary the Audio Studio's deck and the Simple viewer use. The mode chip and model
// name are derived from the clip's own replay record, so all three surfaces agree.
function AudioAssetStage({ asset, models = [], player = null }) {
  const ownPlayer = useAudioTakePlayer();
  const transport = player ?? ownPlayer;
  const run = React.useMemo(() => audioAssetRunGroups([asset], models)[0] ?? null, [asset, models]);
  const loaded = transport.loadedTakeId === asset.id;
  const duration = loaded && transport.duration > 0 ? transport.duration : audioAssetDurationSeconds(asset);
  return (
    <div className="asset-audio-stage">
      {/* With a SHARED player the grid already mounts the one <audio> that transport drives;
          mounting a second here would fight over the same ref. Only a stage that owns its
          transport mounts its own element. */}
      {player ? null : <LoadedAudioElement asset={asset} player={transport} className="asset-grid-audio-el" />}
      <div className="asset-audio-stage__head">
        {run ? (
          <span className={`audio-mode-chip audio-mode-chip--${run.mode}`}>{run.modeLabel}</span>
        ) : null}
        <span className="asset-audio-stage__model">{audioAssetMetaLine(asset, run)}</span>
      </div>
      <div className="asset-audio-stage__wave">
        <AudioWaveform
          asset={asset}
          bars={WAVEFORM_BARS.stage}
          height={150}
          label="Clip"
          onSeek={transport.seekFraction}
          progress={loaded ? transport.progress : 0}
        />
      </div>
      <div className="asset-audio-stage__transport">
        <AudioPlayButton onClick={() => transport.toggleTake(asset)} playing={loaded && transport.isPlaying} size="xl" />
        <AudioClock current={loaded ? transport.currentTime : 0} total={duration} />
      </div>
    </div>
  );
}

function AudioAssetTile({ asset, className, onSelect, onPreview, playing, onTogglePlay }) {
  return (
    <div className={`${className} asset-tile--audio`} onContextMenu={suppressThumbnailContextMenu}>
      <button
        aria-label={`Select ${asset.displayName ?? "audio clip"}`}
        className="asset-tile-open"
        onClick={onSelect}
        onDoubleClick={() => onPreview(asset)}
        type="button"
      />
      <span className="asset-tile-audio-wave">
        <AudioWaveform asset={asset} bars={WAVEFORM_BARS.card} height={92} label={asset.displayName ?? "Clip"} />
      </span>
      <span className="asset-tile-audio-bar">
        <AudioPlayButton
          label={`${playing ? "Pause" : "Play"} ${asset.displayName ?? "clip"}`}
          onClick={onTogglePlay}
          playing={playing}
          size="sm"
        />
        <span className="asset-tile-audio-time">{formatClock(audioAssetDurationSeconds(asset))}</span>
      </span>
      <strong>{asset.displayName}</strong>
      {Array.isArray(asset.tags) && asset.tags.length ? (
        <div className="asset-tile-tags">
          {asset.tags.map((tag) => (
            <span className="asset-tag compact" key={tag}>
              {tag}
            </span>
          ))}
        </div>
      ) : null}
    </div>
  );
}

export function AssetGrid({
  assets,
  onPreview,
  selectedAsset,
  setSelectedAssetId,
  selectedIds = null,
  onToggleSelect = null,
  audioPlayer = null,
  // What an empty grid says; a page may add a help link (SW-7503).
  empty = "No assets in this view",
}) {
  // ONE transport per screen. The Library passes the same instance it gives AssetDetail, so a
  // grid tile and the detail stage can never play two clips over each other; a grid rendered
  // without one (character panels, Pose Library) falls back to its own.
  const ownPlayer = useAudioTakePlayer();
  const player = audioPlayer ?? ownPlayer;
  const loadedAudio = assets.find((asset) => asset.id === player.loadedTakeId) ?? null;
  if (!assets.length) {
    return <div className="empty-panel">{empty}</div>;
  }
  const multi = typeof onToggleSelect === "function";

  return (
    <div className="asset-grid">
      {/* The grid's single <audio>, driven by whichever cell's play button is armed. */}
      <LoadedAudioElement asset={loadedAudio} player={player} className="asset-grid-audio-el" />
      {assets.map((asset) => {
        // In single-select mode the button IS the grid cell, so it carries the
        // windowing class; in multi-select the wrap is the cell (below).
        const tileClasses = ["asset-tile"];
        if (selectedAsset?.id === asset.id) tileClasses.push("active");
        if (!multi) tileClasses.push("asset-tile-windowed");
        const tile = assetCanRenderAsAudio(asset) ? (
          <AudioAssetTile
            asset={asset}
            className={tileClasses.join(" ")}
            onPreview={onPreview}
            onSelect={() => setSelectedAssetId(asset.id)}
            onTogglePlay={() => player.toggleTake(asset)}
            playing={player.loadedTakeId === asset.id && player.isPlaying}
          />
        ) : (
          <button
            className={tileClasses.join(" ")}
            data-asset-id={asset.id}
            onClick={() => setSelectedAssetId(asset.id)}
            onContextMenu={suppressThumbnailContextMenu}
            onDoubleClick={() => onPreview(asset)}
            type="button"
          >
            <AssetThumbnail asset={asset} />
            <strong>{asset.displayName}</strong>
            {Array.isArray(asset.tags) && asset.tags.length ? (
              <div className="asset-tile-tags">
                {asset.tags.map((tag) => (
                  <span className="asset-tag compact" key={tag}>
                    {tag}
                  </span>
                ))}
              </div>
            ) : null}
          </button>
        );
        if (!multi) {
          return React.cloneElement(tile, { key: asset.id });
        }
        const wrapClasses = ["asset-tile-wrap", "asset-tile-windowed"];
        if (selectedIds?.has(asset.id)) wrapClasses.push("selected");
        return (
          <div className={wrapClasses.join(" ")} key={asset.id}>
            <label className="asset-tile-check">
              <input
                aria-label={`Select ${asset.displayName}`}
                checked={Boolean(selectedIds?.has(asset.id))}
                onChange={() => onToggleSelect(asset.id)}
                type="checkbox"
              />
            </label>
            {tile}
          </div>
        );
      })}
    </div>
  );
}

const VQA_LENGTHS = [
  { value: 256, label: "Short (256)" },
  { value: 512, label: "Medium (512)" },
  { value: 1024, label: "Long (1024)" },
];

export function VqaPanel({ asset, entries, pending, onAsk, project, requestedGpu }) {
  const [question, setQuestion] = React.useState("");
  const [maxNewTokens, setMaxNewTokens] = React.useState(256);
  const trimmed = question.trim();
  const draft = project && asset ? {
    projectId: project.id, projectName: project.name, sourceAssetId: asset.id,
    question: trimmed, maxNewTokens, requestedGpu,
  } : null;
  const feedback = usePortableFeedback("vqa", draft, null, Boolean(trimmed));
  const refusal = feedback?.state === "invalid" ? feedback.refusal : null;
  const submit = () => {
    if (!trimmed || pending || portableFeedbackBlocks(feedback)) {
      return;
    }
    onAsk(asset, trimmed, maxNewTokens);
    setQuestion("");
  };

  return (
    <div className="vqa-panel">
      <label className="vqa-ask">
        Ask about this image
        <textarea
          aria-label="Ask about this image"
          onChange={(event) => setQuestion(event.target.value)}
          placeholder="e.g. What is the person wearing?"
          rows={2}
          value={question}
        />
      </label>
      <div className="vqa-controls">
        <label className="vqa-length">
          Response length
          <select
            aria-label="Response length"
            onChange={(event) => setMaxNewTokens(Number(event.target.value))}
            value={maxNewTokens}
          >
            {VQA_LENGTHS.map((option) => (
              <option key={option.value} value={option.value}>{option.label}</option>
            ))}
          </select>
        </label>
        <button disabled={!trimmed || pending || portableFeedbackBlocks(feedback)} onClick={submit} type="button">
          {pending ? "Asking…" : "Ask"}
        </button>
      </div>
      {portableFeedbackStatus(feedback) ? <p role="status">{portableFeedbackStatus(feedback)}</p> : null}
      <ValidationSummary issues={refusal ? [issue.error(refusal.field, refusal.detail)] : []} label="Image question errors" />
      {entries.length ? (
        <ul className="vqa-history">
          {entries.map((entry) => (
            <li key={entry.jobId}>
              <strong>{entry.question}</strong>
              <p>{entry.answer}</p>
            </li>
          ))}
        </ul>
      ) : null}
    </div>
  );
}

// The prompt the model actually encoded when its prompt enhancer rewrote the request (the
// worker-owned `promptEnhancement` fact). A fallback encoded the original, so it shows why instead.
export function EnhancedPromptDetail({ asset }) {
  const fact = asset?.recipe?.rawAdapterSettings?.promptEnhancement;
  if (!fact || typeof fact !== "object") return null;
  if (fact.outcome === "fallback") {
    return <p className="field-hint">Prompt enhancement fell back to the original prompt{fact.fallbackReason ? ` (${fact.fallbackReason})` : ""}.</p>;
  }
  if (typeof fact.effectivePrompt !== "string" || !fact.effectivePrompt) return null;
  return (
    <details className="asset-enhanced-prompt">
      <summary>Enhanced prompt{fact.mode === "moss_recorded_caption" ? " (replayed)" : ""}</summary>
      <p>{fact.effectivePrompt}</p>
    </details>
  );
}

export function AssetDetail({
  asset,
  deleteAsset,
  purgeAsset,
  onPreview,
  onSendImage,
  onSendVideo,
  onSendEditor,
  characters = [],
  onMoveToCharacter,
  updateAssetStatus,
  updateAssetTags,
  tagEditingDisabled = false,
  availableTags,
  vqaEnabled = false,
  vqaEntries = [],
  vqaPending = false,
  vqaProject = null,
  vqaRequestedGpu,
  createVqaJob,
  audioModels = [],
  audioPlayer = null,
  // sc-25682: open the depth action for this image (absent when depth cannot run here).
  onEstimateDepth = null,
}) {
  useMediaTicket();
  if (!asset) {
    return <aside className="asset-detail empty-panel">No asset selected</aside>;
  }

  return (
    <aside className="asset-detail">
      {asset.type === "document" ? (
        <DocumentReader asset={asset} />
      ) : assetCanRenderAsAudio(asset) ? (
        /* Audio gets the play deck rather than a bare <audio controls> inside a button —
           its transport controls can't be nested in the preview button (sc-14391). */
        <AudioAssetStage asset={asset} models={audioModels} player={audioPlayer} />
      ) : (
        <button className="preview-button" onClick={() => onPreview(asset)} type="button">
          <AssetMedia asset={asset} />
          <AudioTrackBadge asset={asset} />
          <AssetVedaOutcome asset={asset} />
        </button>
      )}
      <h3>{asset.displayName}</h3>
      <p>{asset.recipe?.prompt ?? "No prompt"}</p>
      <EnhancedPromptDetail asset={asset} />
      <AssetTags asset={asset} availableTags={availableTags} updateAssetTags={updateAssetTags} disabled={tagEditingDisabled} />
      <RatingControl asset={asset} updateAssetStatus={updateAssetStatus} />
      <CharacterAssetLinker asset={asset} characters={characters} onMoveToCharacter={onMoveToCharacter} />
      <div className="detail-actions">
        <AssetStatusActions
          asset={asset}
          deleteAsset={deleteAsset}
          purgeAsset={purgeAsset}
          updateAssetStatus={updateAssetStatus}
        >
          {asset.type === "image" ? (
            <button onClick={() => onSendImage(asset)} type="button">
              Send to Image
            </button>
          ) : null}
          {asset.type === "image" ? (
            <button onClick={() => onSendVideo(asset)} type="button">
              Send to Video
            </button>
          ) : null}
          {["image", "video", "upload", "frame"].includes(asset.type) ? (
            <button onClick={() => onSendEditor(asset)} type="button">
              Send to Editor
            </button>
          ) : null}
          {onEstimateDepth && asset.type === "image" ? (
            <button onClick={() => onEstimateDepth(asset)} type="button">
              Estimate depth
            </button>
          ) : null}
          {isDepthAsset(asset) ? (
            <a className="button" download href={assetUrl(asset)}>
              Download raw depth (.npy)
            </a>
          ) : null}
          {asset.type === "tensor" ? <a className="button" download href={assetUrl(asset)}>Download exact tensor (.npy)</a> : null}
          {asset.type === "tensor" && asset.extra?.workflowCompanion?.path ? <a className="button" download href={assetUrl({ projectId: asset.projectId, file: { path: asset.extra.workflowCompanion.path } })}>Download portable workflow (.json)</a> : null}
        </AssetStatusActions>
      </div>
      <dl>
        <div>
          <dt>Model</dt>
          <dd>
            {asset.recipe?.model ?? "Unknown"}
            {/* Licence-required attribution (sc-17227 §IV.2, sc-17161). The asset detail is where
                a finished render is inspected and shared from, so the obligation reaches it too.
                `recipe.model` is an id and is never joined back to the catalog, so the component
                resolves it; an unknown id or a model that declares none renders nothing. */}
            <ModelAttribution modelId={asset.recipe?.model ?? ""} />
          </dd>
        </div>
        <div>
          <dt>Duration</dt>
          <dd>{asset.file?.duration ? `${asset.file.duration}s` : "Still"}</dd>
        </div>
        {/* sc-19577. The detail panel is the one surface with room to spell out the difference
            between "measured, and silent" and "never measured", so it renders the row only when the
            worker recorded a verdict — and shows "No" for a genuinely silent render rather than
            hiding it. The compact badge above answers the positive case at a glance; this row is
            what makes a t2va job that produced no soundtrack legible instead of ambiguous. */}
        {assetHasAudioTrack(asset) !== null ? (
          <div>
            <dt>Audio</dt>
            <dd>{assetHasAudioTrack(asset) ? "Yes" : "No"}</dd>
          </div>
        ) : null}
        <div>
          <dt>Generation set</dt>
          <dd>{asset.generationSetId ?? "None"}</dd>
        </div>
        {/* sc-25682: a reloaded depth map states what its values are, where it came from and how it
            was made — read from the persisted sidecar, not from the job that produced it. */}
        {depthAssetDetails(asset).map(([label, value]) => (
          <div key={label}>
            <dt>{label}</dt>
            <dd>{value}</dd>
          </div>
        ))}
      </dl>
      <RefModsUsed asset={asset} />
      {vqaEnabled && asset.type === "image" ? (
        <VqaPanel asset={asset} entries={vqaEntries} pending={vqaPending} onAsk={createVqaJob} project={vqaProject} requestedGpu={vqaRequestedGpu} />
      ) : null}
    </aside>
  );
}

// `actions` renders studio-specific controls beside the shared status actions (e.g. the Video
// Studio's "Continue clip", SW-6060).
export function AssetCard({ asset, deleteAsset, purgeAsset, onPreview, updateAssetStatus, actions = null }) {
  const classes = ["review-card", asset.status?.rejected ? "rejected" : "", asset.status?.trashed ? "trashed" : ""]
    .filter(Boolean)
    .join(" ");
  return (
    <article className={classes}>
      <button className="preview-button" onClick={() => onPreview(asset)} onContextMenu={suppressThumbnailContextMenu} type="button">
        <AssetMedia asset={asset} />
        <LikenessBadge asset={asset} />
        <AudioTrackBadge asset={asset} />
          <AssetVedaOutcome asset={asset} />
      </button>
      <div className="review-actions">
        {actions}
        <AssetStatusActions
          asset={asset}
          deleteAsset={deleteAsset}
          purgeAsset={purgeAsset}
          updateAssetStatus={updateAssetStatus}
        />
      </div>
    </article>
  );
}

// Estimated menu footprint used to keep it inside the viewport (sc-8729). jsdom has
// no layout so we can't measure the real DOM rect; these are conservative defaults
// that the real DOM measurement (below) refines on mount. Reposition-if-overflow is
// asserted against these in tests.
const PREVIEW_MENU_WIDTH = 220;
const PREVIEW_MENU_HEIGHT = 260;
// Estimated "Edit in" submenu panel width used for the right-edge flip decision when
// jsdom has no layout to measure (sc-8749). Matches the CSS min-width.
const SUBMENU_PANEL_WIDTH = 160;

// Clamp a desired {x, y} open-position so the menu box stays within the viewport,
// nudging it left/up when it would overflow the right/bottom edges and never letting
// it go negative. Pure so the clamping is unit-testable without layout.
export function clampMenuPosition(x, y, menuWidth, menuHeight, viewportWidth, viewportHeight) {
  const clampedX = Math.max(0, Math.min(x, Math.max(0, viewportWidth - menuWidth)));
  const clampedY = Math.max(0, Math.min(y, Math.max(0, viewportHeight - menuHeight)));
  return { x: clampedX, y: clampedY };
}

// Self-contained right-click menu for the fullscreen preview (sc-8729). Renders our
// own menu in place of the WKWebView native one (which differs per <img>/<video>),
// opens at the cursor, clamps within the viewport, and closes on outside-click /
// Escape / after any action. Items are passed in so the image vs video variants share
// one component; the "Edit in" entry is a nested submenu.
//   items: [{ key, label, onSelect }] flat action rows
//   submenu: { label, items: [{ key, label, onSelect }] } | null
function PreviewContextMenu({ x, y, items, submenu, onClose }) {
  const menuRef = React.useRef(null);
  const [position, setPosition] = React.useState(() =>
    clampMenuPosition(
      x,
      y,
      PREVIEW_MENU_WIDTH,
      PREVIEW_MENU_HEIGHT,
      typeof window !== "undefined" ? window.innerWidth : PREVIEW_MENU_WIDTH,
      typeof window !== "undefined" ? window.innerHeight : PREVIEW_MENU_HEIGHT,
    ),
  );
  const [submenuOpen, setSubmenuOpen] = React.useState(false);
  // Which side the "Edit in" submenu panel opens on. Default right (CSS left:100%);
  // flip to the left when there isn't room on the right of the viewport (sc-8749).
  const submenuRef = React.useRef(null);
  const submenuPanelRef = React.useRef(null);
  const [submenuFlipLeft, setSubmenuFlipLeft] = React.useState(false);

  // Refine the clamp once we can measure the real rendered box, then focus the menu
  // so keyboard (Escape / arrow traversal) works without a click.
  React.useEffect(() => {
    const node = menuRef.current;
    if (node) {
      const rect = node.getBoundingClientRect?.();
      const width = rect?.width || PREVIEW_MENU_WIDTH;
      const height = rect?.height || PREVIEW_MENU_HEIGHT;
      setPosition(clampMenuPosition(x, y, width, height, window.innerWidth, window.innerHeight));
      node.focus?.();
    }
  }, [x, y]);

  // Close on Escape or on any pointer-down outside the menu.
  React.useEffect(() => {
    const onKeyDown = (event) => {
      if (event.key === "Escape") {
        event.stopPropagation();
        onClose();
      }
    };
    const onPointerDown = (event) => {
      if (!menuRef.current?.contains(event.target)) {
        onClose();
      }
    };
    document.addEventListener("keydown", onKeyDown, true);
    document.addEventListener("mousedown", onPointerDown, true);
    return () => {
      document.removeEventListener("keydown", onKeyDown, true);
      document.removeEventListener("mousedown", onPointerDown, true);
    };
  }, [onClose]);

  // Choose which side the submenu opens on when it becomes visible. Measure the
  // trigger's right edge against the viewport; if the panel (rendered right by
  // default via CSS left:100%) would overflow, flip it to the left. Re-measured on
  // every open so viewport/menu changes are respected (sc-8749).
  React.useEffect(() => {
    if (!submenuOpen) {
      setSubmenuFlipLeft(false);
      return;
    }
    const trigger = submenuRef.current;
    if (!trigger) {
      return;
    }
    const rect = trigger.getBoundingClientRect?.();
    if (!rect) {
      return;
    }
    const viewportWidth = typeof window !== "undefined" ? window.innerWidth : 0;
    const panelWidth = submenuPanelRef.current?.getBoundingClientRect?.().width || SUBMENU_PANEL_WIDTH;
    const roomRight = viewportWidth - rect.right;
    const roomLeft = rect.left;
    // Flip left only when the right side can't fit the panel AND the left side has
    // more room — otherwise keep the default right placement.
    setSubmenuFlipLeft(roomRight < panelWidth && roomLeft > roomRight);
  }, [submenuOpen]);

  const runAction = (onSelect) => {
    onClose();
    onSelect?.();
  };

  return (
    <div
      className="preview-context-menu"
      ref={menuRef}
      role="menu"
      aria-label="Asset actions"
      tabIndex={-1}
      style={{ left: `${position.x}px`, top: `${position.y}px` }}
      onContextMenu={(event) => event.preventDefault()}
    >
      {items.map((item) => (
        <button
          className="preview-context-menu-item"
          key={item.key}
          onClick={() => runAction(item.onSelect)}
          role="menuitem"
          type="button"
        >
          {item.label}
        </button>
      ))}
      {submenu ? (
        <div
          className={`preview-context-menu-submenu${submenuOpen ? " open" : ""}${submenuFlipLeft ? " flip-left" : ""}`}
          onMouseEnter={() => setSubmenuOpen(true)}
          onMouseLeave={() => setSubmenuOpen(false)}
          ref={submenuRef}
        >
          <button
            aria-expanded={submenuOpen}
            aria-haspopup="menu"
            className="preview-context-menu-item preview-context-menu-submenu-trigger"
            onClick={() => setSubmenuOpen((open) => !open)}
            role="menuitem"
            type="button"
          >
            {submenu.label}
            <span aria-hidden="true" className="preview-context-menu-caret">▸</span>
          </button>
          <div
            className="preview-context-menu-submenu-panel"
            ref={submenuPanelRef}
            role="menu"
            aria-label={submenu.label}
          >
            {submenu.items.map((item) => (
              <button
                className="preview-context-menu-item"
                key={item.key}
                onClick={() => runAction(item.onSelect)}
                role="menuitem"
                type="button"
              >
                {item.label}
              </button>
            ))}
          </div>
        </div>
      ) : null}
    </div>
  );
}

// SW-7466: the dataset-mode side panel and thumbnail strip, loaded only when a dataset opens the
// viewer. Each is a retryable lazy interaction: a chunk that fails to load shows Try again in the
// panel's or strip's place, and Try again (or reopening the viewer) imports it afresh rather than
// replaying the failed import. The class puts the loading and failure notices in that grid area.
const DatasetPreviewPanel = lazyInteraction(
  () => import("../screens/training/DatasetPreviewPanel.jsx"),
  "DatasetPreviewPanel",
  "Dataset item",
  { className: "preview-dataset-panel" },
);
const DatasetStrip = lazyInteraction(
  () => import("../screens/training/DatasetPreviewPanel.jsx"),
  "DatasetStrip",
  "Dataset items",
  { className: "preview-dataset-strip" },
);
const noDatasetSubscribe = () => () => {};
const noDatasetSnapshot = () => null;

function FullscreenPreviewComponent({
  asset: requestedAsset,
  dataset = null,
  deleteAsset,
  nextAsset,
  onClose,
  onEditImage,
  onEditInStudio,
  onPreviewAsset,
  onRegenerate,
  onUseRecipe,
  onUseImportedRecipe,
  previousAsset,
  purgeAsset,
  sourceAsset,
  updateAssetStatus,
}) {
  React.useSyncExternalStore(subscribeMediaTicket, getMediaTicket, getMediaTicket);
  // Dataset mode (SW-7466): the dataset editor's live drafts and item actions. A null snapshot
  // means the editor that opened the viewer left (another dataset, another view): close rather
  // than keep acting on a dataset that is no longer on screen.
  const datasetState = React.useSyncExternalStore(
    dataset ? dataset.subscribe : noDatasetSubscribe,
    dataset ? dataset.getSnapshot : noDatasetSnapshot,
  );
  const datasetMode = Boolean(dataset && datasetState);
  // The dataset is the source of truth in dataset mode: the shown item is the live member with the
  // id asked for — never a Library fold of it — so the image, caption, holdout, findings and Remove
  // all act on that member. One that is no longer a member (a draft's uploads are re-keyed when it
  // is first saved) closes the viewer rather than edit captions nobody can see.
  const asset = (datasetMode && datasetState.memberById.get(requestedAsset.id)) || requestedAsset;
  const memberMissing = datasetMode && !datasetState.memberById.has(requestedAsset.id);
  React.useEffect(() => {
    if (dataset && (!datasetState || memberMissing)) onClose();
  }, [dataset, datasetState, memberMissing, onClose]);
  // Dataset mode steps through the grid's items as they were at open, in grid order, resolved
  // against the live members: an item removed from the dataset (or purged from the catalog) drops
  // out of the counter, the strip and next/previous at once.
  const datasetItems = React.useMemo(
    () => (datasetMode ? dataset.scopeIds.map((id) => datasetState.memberById.get(id)).filter(Boolean) : null),
    [datasetMode, dataset, datasetState],
  );
  const datasetIndex = datasetItems ? datasetItems.findIndex((item) => item.id === asset.id) : -1;
  const previousItem = !datasetItems ? previousAsset : datasetIndex > 0 ? datasetItems[datasetIndex - 1] : null;
  const nextItem = !datasetItems ? nextAsset : datasetIndex >= 0 ? datasetItems[datasetIndex + 1] ?? null : null;
  // Which way the user last moved, so removing an item advances in that same direction.
  const directionRef = React.useRef("next");
  const showItem = (item, direction) => {
    directionRef.current = direction;
    onPreviewAsset(item, direction);
  };
  const removeFromDataset = (item) => {
    const target = directionRef.current === "previous" ? previousItem ?? nextItem : nextItem ?? previousItem;
    datasetState.handlers.removeAsset(item.id);
    if (target) onPreviewAsset(target);
    else onClose();
  };
  // Library-only actions (send to a studio/editor, re-run a recipe, rate/discard/delete) act on a
  // Library asset; a dataset item is not one, so dataset mode leaves them out.
  const libraryActions = !datasetMode;
  const { displayedAsset, hasUpscaleVariants, variantMode, setVariantMode } = usePreviewImageVariant(asset);
  const { available: canAnalyze, start: analyze, dialog: analysisDialog } = useImageAiAnalysis({
    asset: assetCanRenderAsImage(displayedAsset) ? displayedAsset : null,
  });
  const analysisOpen = Boolean(analysisDialog);
  const regeneratingRef = React.useRef(false);
  const [regeneration, setRegeneration] = React.useState(null);
  const regenerate = async () => {
    if (regeneratingRef.current) return;
    regeneratingRef.current = true;
    setRegeneration({ assetId: asset.id, pending: true });
    try {
      await onRegenerate(asset);
      setRegeneration(null);
    } catch (error) {
      setRegeneration({ assetId: asset.id, error: error.message || "Could not re-generate this image." });
    } finally {
      regeneratingRef.current = false;
    }
  };

  // Each generated image has its OWN seed on its per-asset recipe (asset.recipe.seed).
  // The generation-set recipe only carries the batch's base seed — shared across every
  // image in the set — so prefer the per-asset seed; otherwise the value never changes
  // as you navigate between siblings of the same set. Guard with `!= null` — seed 0 is valid.
  const seed = assetSeed(asset);
  const hasSeed = seed != null && seed !== "";
  // "Use this recipe" defaults to a random seed (a close variation). Toggle this on
  // to replay THIS image's exact seed for a byte-for-byte reproduction (e.g. PiD upscaling).
  const [keepSeed, setKeepSeed] = React.useState(false);
  React.useEffect(() => {
    setKeepSeed(false);
  }, [asset.id]);

  // The two "Use this recipe" affordances, and why they are mutually exclusive.
  //
  // A GENERATED asset has a recipe recorded beside it by this install, complete with the seed of
  // this exact image — the long-standing path. An IMPORTED one has an envelope read out of the
  // file's own bytes (sc-15949), which is a different recipe from a different machine and reaches
  // the studio through a different seam. Rendering both would put two identical buttons side by
  // side pointing at two different recipes, so the recorded one wins where both somehow exist and
  // the imported one appears where it is the only recipe there is. `hasImportedWorkflow` is also
  // the "and nowhere else" half: no envelope, no button.
  const hasRecordedRecipe = Boolean(
    libraryActions &&
    onUseRecipe &&
      ["image", "video", "vector", "tensor"].includes(asset.type) &&
      (asset.generationSet?.recipe || asset.recipe),
  );
  // `asset.type === "image"` rather than the sibling's `["image", "video"]`: this button launches
  // Image Studio, and there is no video lane behind it. Unreachable today — only the image import
  // path writes `extra.importedWorkflow` — but "unreachable" is a fact about the WRITER, and the
  // day a video envelope kind lands the reader would start offering an image-only prefill for it
  // with nothing in between to notice. The guard belongs on the side that decides what the button
  // does.
  const hasImportedWorkflow = Boolean(
    libraryActions &&
      !hasRecordedRecipe &&
      onUseImportedRecipe &&
      asset.type === "image" &&
      assetImportedWorkflow(asset),
  );

  // Zoom/pan is IMAGES ONLY — video keeps its native <video> controls and gets no
  // zoom overlay/UI (sc-8728). `isVideo` gates the whole zoom surface.
  const isVideo = assetCanRenderAsVideo(displayedAsset);
  const isTensor = displayedAsset.type === "tensor";

  // Side-by-side compare (Original vs Edited) for Image-Studio edits that link back
  // to a source asset still present in the gallery (asset.lineage.sourceAssetId,
  // resolved by App into `sourceAsset`). Unlike the upscale pair the edit stays its
  // OWN Library tile — this is a view-only toggle, never a fold. Excluded for video
  // and for the upscale-variant fold, which owns the footer Original/Upscaled toggle.
  const canCompare =
    !isVideo && !isTensor && !hasUpscaleVariants && asset.recipe?.mode === "edit_image" && Boolean(sourceAsset);
  const [compareMode, setCompareMode] = React.useState(false);
  const toggleCompare = React.useCallback(() => setCompareMode((on) => !on), []);
  // Drop compare when navigating to another asset (prev/next) so it never persists
  // onto a non-edit or an unrelated source pairing.
  React.useEffect(() => {
    setCompareMode(false);
  }, [asset.id]);
  const compareActive = canCompare && compareMode;

  // The mounted zoom viewport, measured by the Zoom in/out buttons. In compare mode this is
  // the original's pane; the two panes are the same size, so either one measures both.
  const viewportRef = React.useRef(null);
  // One view for the whole preview: both compare panes render and drive it.
  const [view, setView] = React.useState(PREVIEW_FIT_VIEW);

  const fitToView = React.useCallback(() => setView(PREVIEW_FIT_VIEW), []);

  // Reset to fit whenever the displayed image changes: prev/next navigation
  // (asset.id) OR a variant toggle (variantMode / the variant's own id). Entering or
  // leaving compare resets too — pan offsets are in viewport pixels and the panes are
  // a different size from the single view.
  React.useEffect(() => {
    fitToView();
  }, [asset.id, variantMode, displayedAsset?.id, compareActive, fitToView]);

  const stageSize = React.useCallback(() => {
    const rect = viewportRef.current?.getBoundingClientRect?.();
    return { width: rect?.width || 0, height: rect?.height || 0 };
  }, []);

  const zoomAtCenter = React.useCallback(
    (factor) => {
      const { width, height } = stageSize();
      const pointer = { x: width / 2, y: height / 2 };
      setView((current) => clampPan(zoomView(current, pointer, factor), width, height));
    },
    [stageSize],
  );

  const zoomIn = React.useCallback(() => zoomAtCenter(PREVIEW_ZOOM_STEP), [zoomAtCenter]);
  const zoomOut = React.useCallback(() => zoomAtCenter(1 / PREVIEW_ZOOM_STEP), [zoomAtCenter]);

  const goPrevious = previousItem ? () => showItem(previousItem, "previous") : null;
  const goNext = nextItem ? () => showItem(nextItem, "next") : null;

  // Right-click context menu (sc-8729). Override the native WKWebView menu on the
  // stage for BOTH the <img> and <video> paths and render our own at the cursor.
  const [contextMenu, setContextMenu] = React.useState(null);
  const closeContextMenu = React.useCallback(() => setContextMenu(null), []);
  React.useEffect(closeContextMenu, [displayedAsset.id, displayedAsset.projectId, closeContextMenu]);

  // True-fullscreen mode for the viewer. In fullscreen every chrome affordance is
  // hidden EXCEPT prev/next nav and the zoom controls; the right-click menu still
  // works and Esc exits. Desktop drives the native Tauri window; a remote browser
  // uses the HTML5 Fullscreen API (both live in runtime.js:setViewerFullscreen).
  const [isFullscreen, setIsFullscreen] = React.useState(false);
  // Mirror into a ref so the unmount cleanup can exit fullscreen without re-running
  // its effect on every toggle.
  const fullscreenRef = React.useRef(false);
  React.useEffect(() => {
    fullscreenRef.current = isFullscreen;
  }, [isFullscreen]);

  const enterFullscreen = React.useCallback(async () => {
    try {
      await setViewerFullscreen(true);
      setIsFullscreen(true);
    } catch {
      // Entering fullscreen failed (unsupported / permission) — stay windowed.
      setIsFullscreen(false);
    }
  }, []);

  const exitFullscreen = React.useCallback(async () => {
    setIsFullscreen(false);
    try {
      await setViewerFullscreen(false);
    } catch {
      // Nothing actionable if the window/page won't leave fullscreen.
    }
  }, []);

  // Browser path only: the engine owns Esc-to-exit and emits `fullscreenchange`, so
  // sync our state when the user leaves fullscreen natively (Esc, F11, browser UI).
  // Desktop never enters HTML5 fullscreen, so this stays a no-op there.
  React.useEffect(() => {
    if (isDesktop || typeof document === "undefined") {
      return undefined;
    }
    const onChange = () => setIsFullscreen(isPageFullscreen());
    document.addEventListener("fullscreenchange", onChange);
    return () => document.removeEventListener("fullscreenchange", onChange);
  }, []);

  // Esc exits fullscreen on the desktop path: native macOS window fullscreen does not
  // consume Esc, so we handle it here. Capture phase + stopPropagation so it beats the
  // Modal's Escape-to-close — the FIRST Esc drops out of fullscreen, a SECOND closes
  // the preview. When a context menu is open we defer to it (it closes on Esc first).
  React.useEffect(() => {
    if (!isFullscreen || typeof document === "undefined") {
      return undefined;
    }
    const onKeyDown = (event) => {
      if (event.key !== "Escape" || contextMenu || analysisOpen) {
        return;
      }
      event.preventDefault();
      event.stopPropagation();
      exitFullscreen();
    };
    document.addEventListener("keydown", onKeyDown, true);
    return () => document.removeEventListener("keydown", onKeyDown, true);
  }, [isFullscreen, contextMenu, analysisOpen, exitFullscreen]);

  // Left/Right arrows mirror the prev/next buttons; the open context menu keeps its own keys.
  const stageRef = React.useRef(null);
  usePreviewArrowNavigation({ rootRef: stageRef, enabled: !contextMenu && !analysisOpen, onPrevious: goPrevious, onNext: goNext });

  // Never leave the OS window/page stuck in fullscreen if the preview unmounts while
  // active (collection exhausted mid-fullscreen, external close).
  React.useEffect(
    () => () => {
      if (fullscreenRef.current) {
        setViewerFullscreen(false).catch(() => {});
      }
    },
    [],
  );

  // Rebuild the menu items on open so the actions close over the current asset.
  // Image gets the zoom rows; video omits them. Reveal is desktop-only.
  const openContextMenu = React.useCallback(
    (event) => {
      event.preventDefault();
      // Save As / Reveal target the DISPLAYED variant — what the user is actually
      // looking at, including the upscaled variant (sc-8749). The remaining footer
      // actions stay on the base `asset`.
      const items = [
        { key: "save-as", label: "Save As…", onSelect: () => saveAssetAs(displayedAsset) },
      ];
      if (canAnalyze) {
        items.push({ key: "analyze-ai", label: "Analyze for AI", onSelect: () => {
          // The menu row unmounts when selected. The preview remains available for focus restore.
          stageRef.current?.closest('[role="dialog"]')?.focus({ preventScroll: true });
          analyze();
        } });
      }
      // sc-15953: a copy with the embedded recipe removed, for sharing an image without the
      // prompt that made it. Offered only for PNGs, the one format the envelope rides in. The
      // asset itself is untouched — this writes one copy differently, it does not clean the
      // library, which is why the label says "Save a copy". The label is the shared constant so
      // the menu, the button beside Save As and the settings copy that tells you to use it cannot
      // name three different controls.
      if (assetCanCarryWorkflow(displayedAsset)) {
        items.push({
          key: "save-as-without-workflow",
          label: `${SAVE_WITHOUT_WORKFLOW_LABEL}…`,
          onSelect: () => saveAssetAs(displayedAsset, { withoutWorkflow: true }),
        });
      }
      if (isDesktop) {
        items.push({ key: "reveal", label: "Reveal in Finder/Explorer", onSelect: () => revealAsset(displayedAsset) });
      }
      // Fullscreen toggle stays in the menu in BOTH states so it is always mouse-
      // reachable — the enter button in the top bar is hidden once fullscreen.
      items.push({
        key: "fullscreen",
        label: isFullscreen ? "Exit full screen" : "Full screen",
        onSelect: isFullscreen ? exitFullscreen : enterFullscreen,
      });
      if (canCompare) {
        items.push({
          key: "compare",
          label: compareActive ? "Exit compare" : "Compare with original",
          onSelect: toggleCompare,
        });
      }
      if (!isVideo && !isTensor) {
        items.push({ key: "zoom-in", label: "Zoom In", onSelect: zoomIn });
        items.push({ key: "zoom-out", label: "Zoom Out", onSelect: zoomOut });
        items.push({ key: "fit", label: "Fit to View", onSelect: fitToView });
      }
      const submenuItems = [];
      if (libraryActions && onEditImage && !isVectorAsset(asset) && !isTensor) {
        submenuItems.push({ key: "image-editor", label: "Image Editor", onSelect: () => onEditImage(displayedAsset) });
      }
      if (libraryActions && onEditInStudio && !isVectorAsset(asset) && !isTensor) {
        submenuItems.push({ key: "image-studio", label: "Image Studio", onSelect: () => onEditInStudio(asset) });
      }
      const submenu = submenuItems.length ? { label: "Edit in", items: submenuItems } : null;
      setContextMenu({ x: event.clientX, y: event.clientY, items, submenu });
    },
    [
      asset,
      displayedAsset,
      canAnalyze,
      analyze,
      isVideo,
      isTensor,
      isFullscreen,
      enterFullscreen,
      exitFullscreen,
      zoomIn,
      zoomOut,
      fitToView,
      libraryActions,
      onEditImage,
      onEditInStudio,
      canCompare,
      compareActive,
      toggleCompare,
    ],
  );

  const assetName = asset.displayName ?? asset.file?.path?.split("/").pop() ?? "";
  return (
    <>
    <Modal
      className={`preview-modal${datasetMode ? " is-dataset" : ""}${isFullscreen ? " is-fullscreen" : ""}`}
      help={false}
      label="Asset preview"
      onClose={onClose}
    >
      <div className="preview-modal-topbar">
        {datasetMode ? (
          <>
            <div className="preview-modal-meta preview-dataset-meta">
              <strong>{assetName}</strong>
              <span>
                {datasetIndex >= 0 ? `${datasetIndex + 1} of ${datasetItems.length} · ` : ""}
                {datasetState.filterLabel} filter · {datasetState.datasetName}
              </span>
            </div>
            <span className="preview-dataset-keys">← → move · Esc close</span>
          </>
        ) : null}
        <button
          aria-label="Enter full screen"
          className="preview-fullscreen-button"
          onClick={enterFullscreen}
          title="Full screen"
          type="button"
        >
          <Icon.Maximize size={16} />
          <span>Full screen</span>
        </button>
        <button className="modal-close" onClick={onClose} type="button">
          Close
        </button>
      </div>
      <div className="preview-modal-stage" onContextMenu={openContextMenu} ref={stageRef}>
          <button
            aria-label="Previous asset"
            className="preview-nav-button previous"
            disabled={!previousItem}
            onClick={() => goPrevious?.()}
            type="button"
          >
            <Icon.ArrowLeft size={18} />
          </button>
          {compareActive ? (
            <div className="preview-compare" key="compare-viewport" role="group" aria-label="Original and edited image side by side">
              <figure className="preview-compare-pane">
                <PreviewZoomViewport asset={sourceAsset} ref={viewportRef} setView={setView} uniformFit view={view} />
                <figcaption>Original</figcaption>
              </figure>
              <figure className="preview-compare-pane">
                <PreviewZoomViewport asset={asset} setView={setView} uniformFit view={view} />
                <figcaption>Edited</figcaption>
              </figure>
            </div>
          ) : isVideo || isTensor ? (
            <AssetMedia asset={displayedAsset} />
          ) : (
            <PreviewZoomViewport asset={displayedAsset} key="zoom-viewport" ref={viewportRef} setView={setView} view={view} />
          )}
          <LikenessBadge asset={asset} />
          <AudioTrackBadge asset={asset} />
          <button
            aria-label="Next asset"
            className="preview-nav-button next"
            disabled={!nextItem}
            onClick={() => goNext?.()}
            type="button"
          >
            <Icon.ArrowRight size={18} />
          </button>
          {isVideo || isTensor ? null : (
            <div className="preview-zoom-controls" role="group" aria-label="Zoom controls">
              <button
                aria-label="Zoom out"
                disabled={view.scale <= PREVIEW_MIN_SCALE}
                onClick={zoomOut}
                title="Zoom out"
                type="button"
              >
                <Icon.Minus size={16} />
              </button>
              <button aria-label="Fit to view" onClick={fitToView} title="Fit to view" type="button">
                Fit
              </button>
              <button
                aria-label="Zoom in"
                disabled={view.scale >= PREVIEW_MAX_SCALE}
                onClick={zoomIn}
                title="Zoom in"
                type="button"
              >
                <Icon.Plus size={16} />
              </button>
            </div>
          )}
          {contextMenu ? (
            <PreviewContextMenu
              x={contextMenu.x}
              y={contextMenu.y}
              items={contextMenu.items}
              submenu={contextMenu.submenu}
              onClose={closeContextMenu}
            />
          ) : null}
          {isFullscreen ? (
            <div className="preview-fullscreen-hint" role="status">
              Press <kbd>Esc</kbd> to exit full screen
            </div>
          ) : null}
        </div>
        {datasetMode && datasetIndex >= 0 ? (
          <DatasetStrip currentIndex={datasetIndex} onSelect={showItem} scope={datasetItems} />
        ) : null}
        <footer>
          {datasetMode ? null : (
            <div className="preview-modal-meta">
              <strong>{asset.displayName}</strong>
              <span>{asset.recipe?.model}</span>
            </div>
          )}
          <AssetVedaOutcome asset={asset} />
          <AttentionExecutionNote asset={asset} />
          <RefModsUsed asset={asset} />
          {hasUpscaleVariants ? (
            <div className="segmented-control compact-segment preview-variant-toggle" role="group" aria-label="Image variant">
              <button
                aria-pressed={variantMode === "original"}
                className={variantMode === "original" ? "active" : ""}
                onClick={() => setVariantMode("original")}
                type="button"
              >
                Original
              </button>
              <button
                aria-pressed={variantMode === "upscaled"}
                className={variantMode === "upscaled" ? "active" : ""}
                onClick={() => setVariantMode("upscaled")}
                type="button"
              >
                Upscaled
              </button>
            </div>
          ) : null}
          {canCompare ? (
            <button
              aria-pressed={compareActive}
              className={`preview-compare-toggle${compareActive ? " active" : ""}`}
              onClick={toggleCompare}
              title={compareActive ? "Exit side-by-side compare" : "Compare this edit with the original image"}
              type="button"
            >
              <Icon.Columns size={16} />
              <span>{compareActive ? "Exit compare" : "Compare original"}</span>
            </button>
          ) : null}
          <div className="preview-actions">
            {canAnalyze ? <button onClick={analyze} type="button">Analyze for AI</button> : null}
            {/* Simple, discoverable Save As path — present in desktop AND browser (sc-8729).
                Saves the DISPLAYED variant (upscaled when shown), not the base asset (sc-8749). */}
            <button onClick={() => saveAssetAs(displayedAsset)} type="button">
              Save As…
            </button>
            {isTensor && displayedAsset.extra?.workflowCompanion?.path ? <a download href={assetUrl({ projectId: displayedAsset.projectId, file: { path: displayedAsset.extra.workflowCompanion.path } })}>Download portable workflow (.json)</a> : null}
            {/* Its without-the-recipe sibling (sc-15953). The option existed only behind a
                right-click, which makes "discoverable" untrue for the one action a user takes
                specifically because they are about to send the file to someone else. PNGs only —
                the envelope rides in no other format, and offering it elsewhere would imply the
                file might be carrying one. */}
            {assetCanCarryWorkflow(displayedAsset) ? (
              <button
                onClick={() => saveAssetAs(displayedAsset, { withoutWorkflow: true })}
                title="Write one copy with the embedded recipe removed. The asset itself is left alone."
                type="button"
              >
                {SAVE_WITHOUT_WORKFLOW_LABEL}…
              </button>
            ) : null}
            {/* Videos re-run from their recipe exactly as images do, seed and all (sc-12324) —
                the affordance follows the recipe, not the media type. */}
            {hasRecordedRecipe ? (
              <>
                {hasSeed ? (
                  <label className="checkline preview-keep-seed" title="Reuse the exact seed for a byte-for-byte rerun">
                    <input checked={keepSeed} onChange={(event) => setKeepSeed(event.target.checked)} type="checkbox" />
                    Keep seed
                  </label>
                ) : null}
                <button onClick={() => onUseRecipe(asset, { keepSeed })} type="button">
                  Use this recipe
                </button>
              </>
            ) : null}
            {/* Re-generate (image only): like "Use this recipe" but skips the studio and
                enqueues the recipe straight to the queue with a FRESH random seed. The
                always-new seed is the point — a one-click close variation. Image-only: the
                queue behind this button is the image lane; video/vector re-runs have studios,
                not a direct image queue. */}
            {onRegenerate && asset.type === "image" && hasRecordedRecipe ? (
              <button
                disabled={Boolean(regeneration?.pending)}
                onClick={regenerate}
                title="Add a new variation to the queue without leaving this image"
                type="button"
              >
                Re-Generate
              </button>
            ) : null}
            {regeneration?.assetId === asset.id && regeneration.error ? (
              <span role="alert">{regeneration.error}</span>
            ) : null}
            {/* An image someone else made, imported here, carrying the recipe that made it in its
                own bytes (sc-15949 → sc-15952). It has no recorded recipe of its own — nothing on
                this install generated it — so the button above is absent and this one takes its
                place. Deliberately EXCLUSIVE of it: an asset with both would offer "Use this
                recipe" twice, pointing at two different recipes, and nothing on screen would say
                which was which. */}
            {hasImportedWorkflow ? (
              <button
                onClick={() => onUseImportedRecipe(asset)}
                title="This image carries the recipe that made it"
                type="button"
              >
                Use this recipe
              </button>
            ) : null}
            {libraryActions && onEditImage && asset.type === "image" ? (
              <button onClick={() => onEditImage(displayedAsset)} type="button">
                Edit
              </button>
            ) : null}
            {libraryActions ? (
              <AssetStatusActions
                asset={asset}
                deleteAsset={deleteAsset}
                danger
                purgeAsset={purgeAsset}
                updateAssetStatus={updateAssetStatus}
              />
            ) : null}
          </div>
        </footer>
        {datasetMode ? (
          <DatasetPreviewPanel asset={asset} onRemove={removeFromDataset} state={datasetState} />
        ) : null}
    </Modal>
    {analysisDialog ? (
      <React.Suspense fallback={null}>
        <ImageAiAnalysisDialog {...analysisDialog} />
      </React.Suspense>
    ) : null}
    </>
  );
}

export const FullscreenPreview = React.memo(FullscreenPreviewComponent);
