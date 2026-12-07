import { useEffect, useRef, useState } from "react";
import { catalogVideoUrl } from "../api/catalogsMedia.js";

export function formatCatalogVideoTime(microseconds) {
  const milliseconds = Math.floor(microseconds / 1000);
  const minutes = Math.floor(milliseconds / 60000);
  const seconds = Math.floor(milliseconds / 1000) % 60;
  return `${minutes}:${String(seconds).padStart(2, "0")}.${String(milliseconds % 1000).padStart(3, "0")}`;
}

export function CatalogVideoShotEditor({ catalogId, record, disabled, onEdit, seekRequest, onSeekHandled }) {
  const videoRef = useRef(null);
  const shot = record.metadata.videoShot;
  const [wholeSource, setWholeSource] = useState(false);
  const [start, setStart] = useState({ frame: String(shot.startFrame) });
  const [end, setEnd] = useState({ frame: String(shot.endFrame) });
  const [loadedSource, setLoadedSource] = useState("");
  const [playbackError, setPlaybackError] = useState(false);
  const playbackStart = shot.startUs / 1000000;
  const playbackEnd = shot.endUs / 1000000;
  const mediaUrl = catalogVideoUrl(catalogId, record.id);
  const hasMetadata = loadedSource === mediaUrl;
  const lastPlayhead = useRef(playbackStart);

  function handleMetadata(event) {
    const video = event.currentTarget;
    const minimum = wholeSource ? 0 : playbackStart;
    const maximum = wholeSource && Number.isFinite(video.duration) ? video.duration : playbackEnd;
    video.currentTime = Math.min(maximum, Math.max(minimum, lastPlayhead.current));
    setLoadedSource(mediaUrl);
    setPlaybackError(false);
  }

  useEffect(() => {
    const video = videoRef.current;
    if (!hasMetadata || !video?.requestVideoFrameCallback || wholeSource) return undefined;
    let handle;
    function enforcePlaybackEnd(_now, metadata) {
      lastPlayhead.current = Math.min(playbackEnd, metadata.mediaTime);
      if (metadata.mediaTime >= playbackEnd) video.pause();
      handle = video.requestVideoFrameCallback(enforcePlaybackEnd);
    }
    handle = video.requestVideoFrameCallback(enforcePlaybackEnd);
    return () => video.cancelVideoFrameCallback(handle);
  }, [hasMetadata, playbackEnd, wholeSource]);

  useEffect(() => {
    if (!hasMetadata || !seekRequest || !videoRef.current) return;
    const video = videoRef.current;
    video.pause();
    video.currentTime = Math.max(playbackStart, Math.min(playbackEnd, seekRequest.microseconds / 1000000));
    lastPlayhead.current = video.currentTime;
    onSeekHandled(seekRequest);
  }, [hasMetadata, onSeekHandled, playbackStart, playbackEnd, seekRequest]);

  function constrainPlayback(event) {
    if (!hasMetadata) return;
    const video = event.currentTarget;
    if (wholeSource) {
      lastPlayhead.current = video.currentTime;
      return;
    }
    if (video.currentTime < playbackStart) video.currentTime = playbackStart;
    if (video.currentTime >= playbackEnd) video.pause();
    lastPlayhead.current = Math.min(video.currentTime, playbackEnd);
  }

  function resumeShot(event) {
    if (!hasMetadata || wholeSource) return;
    const video = event.currentTarget;
    if (video.currentTime < playbackStart || video.currentTime >= playbackEnd) {
      video.currentTime = playbackStart;
    }
  }

  function playheadUs() {
    const time = videoRef.current?.currentTime;
    return Number.isFinite(time) ? Math.round(time * 1000000) : null;
  }

  function selectPlayhead(setBound) {
    const atUs = playheadUs();
    if (atUs !== null) setBound({ atUs });
  }

  function boundForRequest(bound) {
    if ("atUs" in bound) return bound;
    if (!/^\d+$/.test(bound.frame)) return null;
    const frame = Number(bound.frame);
    return Number.isSafeInteger(frame) && frame <= shot.frameCount ? { frame } : null;
  }

  const startBound = boundForRequest(start);
  const endBound = boundForRequest(end);

  function submitBounds(operation) {
    if (startBound && endBound) onEdit({ operation, start: startBound, end: endBound });
  }

  const boundFields = [
    ["Start frame", start, setStart],
    ["End frame (exclusive)", end, setEnd],
  ];
  return (
    <div className="catalog-video-editor">
      <video
        aria-label="Original video preview"
        controls
        onError={() => { setPlaybackError(true); setLoadedSource(""); }}
        onLoadedMetadata={handleMetadata}
        onPlay={resumeShot}
        onSeeking={constrainPlayback}
        onSeeked={constrainPlayback}
        onTimeUpdate={constrainPlayback}
        playsInline
        preload="metadata"
        ref={videoRef}
        src={mediaUrl}
      />
      {playbackError ? <p className="notice error">The browser could not play this source video. If the file changed, rescan the folder.</p> : null}
      <label className="catalog-curation-check">
        <input checked={wholeSource} onChange={(event) => setWholeSource(event.target.checked)} type="checkbox" />
        Browse the full source
      </label>
      <div className="catalog-video-bounds">
        {boundFields.map(([label, bound, setBound]) => (
          <div key={label}>
            <label className="settings-field">
              <span>{label}</span>
              <input
                min="0"
                max={shot.frameCount}
                step="1"
                onChange={(event) => setBound({ frame: event.target.value })}
                type="number"
                value={bound.frame ?? ""}
              />
            </label>
            <button className="secondary-action" disabled={disabled || !hasMetadata}
              onClick={() => selectPlayhead(setBound)} type="button">Use playhead for {label.startsWith("Start") ? "start" : "end"}</button>
            {"atUs" in bound ? <small>Snap to {formatCatalogVideoTime(bound.atUs)}</small> : null}
          </div>
        ))}
      </div>
      <div className="catalog-record-review-actions">
        <button className="secondary-action" disabled={disabled || !startBound || !endBound}
          onClick={() => submitBounds("trim")} type="button">Apply trim</button>
        <button className="secondary-action" disabled={disabled || !hasMetadata} onClick={() => {
          const atUs = playheadUs();
          if (atUs !== null) onEdit({ operation: "split", atUs });
        }} type="button">Split at playhead</button>
        <button className="secondary-action" disabled={disabled || !startBound || !endBound}
          onClick={() => submitBounds("add")} type="button">Add as new shot</button>
      </div>
    </div>
  );
}
