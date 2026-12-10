import { usePageLeaveGuard } from "../hooks/usePageLeaveGuard.js";
import { timelineEdit, applyTimelineEdit, invertTimelineEdit } from "../timelineEdits.js";
import React, { useEffect, useMemo, useRef, useState } from "react";
import { assetCanRenderAsAudio, assetCanRenderAsImage, assetCanRenderAsVideo } from "../components/assetMedia.jsx";
import { formatTimecode } from "../formatting.js";
import {
  ensureItemVersionFields,
  itemDuration,
  sourceTimestampAtPlayhead,
  timelineDuration,
  trackItems,
} from "../timeline.js";
import { useAppStatic } from "../context/AppContext.js";
import { useScreenActive } from "../context/ScreenActiveContext.js";
import { appConfirm } from "../appConfirm.jsx";
import { EditorGuides } from "../components/editor/EditorGuides.jsx";
import { EditorModeSwitch } from "../components/editor/EditorModeSwitch.jsx";
import { EditorToolbar } from "../components/editor/EditorToolbar.jsx";
import { MediaBin } from "../components/editor/MediaBin.jsx";
import { ProgramMonitor } from "../components/editor/ProgramMonitor.jsx";
import { GenerationRail } from "../components/editor/GenerationRail.jsx";
import { StoryboardStrip } from "../components/editor/StoryboardStrip.jsx";
import { Timeline } from "../components/editor/Timeline.jsx";
import { FilmWorkspace } from "../components/editor/FilmWorkspace.jsx";
import { FILM_SHOT_STATE_LABELS, filmRunSummary, filmShotState } from "../components/editor/filmShotState.js";
import { useEditorGeneration } from "../components/editor/useEditorGeneration.js";
import { ZOOM_MIN, ZOOM_MAX, ZOOM_STEP, MAIN_TRACK_ID } from "../components/editor/editorUtils.js";
import { timelineAudioPlan } from "../timelineAudio.js";
import { TimelineAudio } from "../components/editor/TimelineAudio.jsx";
import { videoEditorHelp } from "../components/editor/videoEditor.help.js";
import { HelpLink } from "../help/HelpLink.jsx";
import { useHelpSubView, useRestoredSubView } from "../help/useHelpSubView.js";

export function EditorScreen() {
  const app = useAppStatic();
  const {
    activeProject,
    activeTimeline,
    mediaAssets,
    setPreviewAsset,
    sendAssetToVideo,
    createTimeline,
    extractTimelineFrame,
    exportTimeline,
    queueTimelineVideoJob,
    saveTimeline,
    resolveTimelineTrim,
    selectedTimelineId,
    setActiveTimeline,
    setSelectedTimelineId,
    isActiveTimelineDirty,
    timelines,
  } = app;
  const liveTimelineRef = useRef(activeTimeline);
  liveTimelineRef.current = activeTimeline;
  const assets = mediaAssets;
  const binAssets = useMemo(() => assets.filter((asset) => !asset.status?.trashed), [assets]);
  const gen = useEditorGeneration({ context: app });

  const [selectedItemId, setSelectedItemId] = useState(null);
  const [selectionKind, setSelectionKind] = useState(null); // clip | audio | gap | key | marker
  const [selectedGap, setSelectedGap] = useState(null);
  const [selectedMarker, setSelectedMarker] = useState(null);
  const [playheadSeconds, setPlayheadSeconds] = useState(0);
  const [isPlaying, setIsPlaying] = useState(false);
  const [zoom, setZoom] = useState(1);
  const [snap, setSnap] = useState(true);
  const [history, setHistory] = useState([]);
  const [future, setFuture] = useState([]);
  const [trackVisible, setTrackVisible] = useState({});
  const [trackSoloed, setTrackSoloed] = useState({});
  const [markers] = useState([]); // Local UI markers only — no persisted marker model yet (audit).
  const [timelineNotice, setTimelineNotice] = useState("");
  // Film plans and renders shots; Timeline is the manual cut. A project with no timeline
  // opens on Film so the script path is the first thing an operator sees.
  // Back from Help returns to this mode (film or timeline) (E4).
  const restoredMode = useRestoredSubView(videoEditorHelp, "mode");
  const [mode, setMode] = useState(restoredMode ?? (activeTimeline ? "timeline" : "film"));
  // The help icon opens the Film or Timeline section; FilmWorkspace reports the Film step (SW-7500).
  // Without a project neither mode shows, so nothing is reported.
  useHelpSubView(videoEditorHelp, { mode: activeProject ? mode : null });
  const [film, setFilm] = useState({ draft: null, run: null });
  const [filmViewRequest, setFilmViewRequest] = useState(null);
  // A mode restored on the way back from Help was the operator's choice.
  const modeChosen = useRef(restoredMode != null);
  // Timelines hydrate after this screen mounts. Until the operator picks a mode or works in
  // Film, follow the project: an existing timeline opens on Timeline, as it did before Film
  // mode existed. A film run delivering the project's first timeline must not pull the
  // operator out of Film, so any Film interaction counts as choosing.
  const modeProjectId = useRef(activeProject?.id);
  useEffect(() => {
    if (modeProjectId.current !== activeProject?.id) {
      modeProjectId.current = activeProject?.id;
      modeChosen.current = false;
      setMode(activeTimeline?.id ? "timeline" : "film");
    } else if (activeTimeline?.id && !modeChosen.current) setMode("timeline");
  }, [activeProject?.id, activeTimeline?.id]);
  const engageFilm = useRef(() => { modeChosen.current = true; }).current;
  // The film run is re-read every two seconds; only a changed record should re-render the editor.
  const acceptFilm = useRef((next) => setFilm((current) => (
    current.draft === next.draft && JSON.stringify(current.run) === JSON.stringify(next.run) ? current : next
  ))).current;
  const previewVideoRef = useRef(null);
  const screenActive = useScreenActive();
  usePageLeaveGuard(() => !isActiveTimelineDirty?.() || appConfirm({
    title: "Leave Video Editor?", message: "Discard unsaved timeline edits and leave?",
    confirmLabel: "Discard & leave", cancelLabel: "Stay", tone: "danger",
  }));

  const assetsById = useMemo(() => new Map(assets.map((asset) => [asset.id, asset])), [assets]);
  const trackKindById = useMemo(() => {
    const map = new Map();
    (activeTimeline?.tracks ?? []).forEach((track) => map.set(track.id, track.kind));
    return map;
  }, [activeTimeline]);
  const selectedItem = useMemo(() => {
    if (!activeTimeline) {
      return null;
    }
    return activeTimeline.tracks.flatMap((track) => track.items).find((item) => item.id === selectedItemId) ?? null;
  }, [activeTimeline, selectedItemId]);
  const selectedAsset = assetsById.get(selectedItem?.assetId) ?? null;
  const selectedTrack = activeTimeline?.tracks?.find((track) => track.items.some((item) => item.id === selectedItemId)) ?? null;
  const audioPlan = useMemo(() => timelineAudioPlan(activeTimeline, trackSoloed), [activeTimeline, trackSoloed]);
  const timelineAudioRef = useRef(null);
  const duration = audioPlan.duration;
  const timelinePlayhead = audioPlan.toTimelineTime(playheadSeconds);
  const monitorItem = isPlaying
    ? [...audioPlan.pictures].reverse().find((item) => audioPlan.toPictureTime(Number(item.timelineStart) || 0) <= playheadSeconds) ?? selectedItem
    : selectedItem;
  const monitorAsset = assetsById.get(monitorItem?.assetId) ?? selectedAsset;
  const mainTrack = activeTimeline?.tracks?.find((track) => track.id === MAIN_TRACK_ID || track.kind === "video") ?? null;
  const mainClips = mainTrack ? trackItems(mainTrack) : [];
  const isSelectedAi = useMemo(() => {
    const history = monitorItem?.versionHistory ?? [];
    return history.some((entry) => ["extension", "bridge", "replacement"].includes(entry?.source));
  }, [monitorItem]);

  useEffect(() => {
    setHistory([]);
    setFuture([]);
    setSelectedItemId(null);
    setSelectionKind(null);
    setPlayheadSeconds(0);
    setIsPlaying(false);
  }, [activeTimeline?.id]);

  useEffect(() => {
    const media = previewVideoRef.current;
    if (!media || !monitorItem || (!assetCanRenderAsVideo(monitorAsset) && !assetCanRenderAsAudio(monitorAsset))) return;
    const start = audioPlan.toPictureTime(Number(monitorItem.timelineStart) || 0);
    const position = sourceTimestampAtPlayhead(monitorItem, (Number(monitorItem.timelineStart) || 0) + Math.max(0, playheadSeconds - start));
    media.playbackRate = Math.max(0.1, Number(monitorItem.speed) || 1);
    media.muted = true;
    if (!isPlaying || Math.abs(media.currentTime - position) > 0.12) media.currentTime = position;
    if (isPlaying && screenActive && assetCanRenderAsVideo(monitorAsset)) {
      void media.play().catch(() => {});
    } else media.pause();
  }, [audioPlan, monitorItem, monitorAsset, playheadSeconds, isPlaying, screenActive]);

  useEffect(() => {
    if (playheadSeconds >= duration || !screenActive) setIsPlaying(false);
  }, [playheadSeconds, duration, screenActive]);

  // Playhead transport: a rAF loop advances the playhead across the whole timeline while
  // playing, stopping at the end. Only runs while foregrounded.
  useEffect(() => {
    if (!isPlaying || !screenActive || duration <= 0 || typeof window.requestAnimationFrame !== "function") {
      return undefined;
    }
    let raf = 0;
    let last = performance.now();
    const tick = (now) => {
      const dt = (now - last) / 1000;
      last = now;
      setPlayheadSeconds((prev) => {
        const next = prev + dt;
        return Math.min(next, duration);
      });
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [isPlaying, screenActive, duration]);

  function togglePreviewPlayback() {
    if (isPlaying) {
      timelineAudioRef.current?.pause();
      setIsPlaying(false);
      return;
    }
    const position = playheadSeconds >= duration ? 0 : playheadSeconds;
    if (timelineAudioRef.current?.start(position) === false) return;
    setPlayheadSeconds(position);
    setIsPlaying(true);
  }

  function handleAudioPreviewError(error) {
    setIsPlaying(false);
    setTimelineNotice(`Audio preview could not play this cut: ${error.message || "media unavailable"}. The saved edit is unchanged.`);
  }

  const shortcutStateRef = useRef({ undo, redo, removeSelectedItem, selectedItemId, screenActive, togglePreviewPlayback });
  shortcutStateRef.current = { undo, redo, removeSelectedItem, selectedItemId, screenActive, togglePreviewPlayback };

  useEffect(() => {
    function onKeyDown(event) {
      const { undo, redo, removeSelectedItem, selectedItemId, screenActive, togglePreviewPlayback } = shortcutStateRef.current;
      // Under selective keep-alive (sc-11959) this editor stays mounted and this window
      // listener stays subscribed even when another view is foregrounded, so gate every
      // shortcut on the active flag — a backgrounded timeline must never eat Space (play),
      // undo/redo, or Delete meant for the visible screen (sc-13589). Read it from the ref
      // so the once-subscribed listener always sees the latest value.
      if (!screenActive) {
        return;
      }
      const target = event.target;
      if (["INPUT", "TEXTAREA", "SELECT"].includes(target?.tagName) || target?.isContentEditable || target?.closest?.('[contenteditable="true"]')) {
        return;
      }
      if (event.code === "Space") {
        if (target?.closest?.('button, a, [role="button"], [role="tab"]')) return;
        event.preventDefault();
        togglePreviewPlayback();
      }
      if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === "z") {
        event.preventDefault();
        event.shiftKey ? redo() : undo();
      }
      if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === "y") {
        event.preventDefault();
        redo();
      }
      if ((event.key === "Delete" || event.key === "Backspace") && selectedItemId) {
        event.preventDefault();
        removeSelectedItem();
      }
    }
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, []);

  function commit(nextTimeline) {
    if (!activeTimeline) {
      return;
    }
    setHistory((items) => [...items.slice(-24), timelineEdit(activeTimeline, nextTimeline)]);
    setFuture([]);
    setActiveTimeline({ ...nextTimeline, duration: timelineDuration(nextTimeline) });
  }

  function normalizeTimelineItem(item) {
    const start = Number(item.timelineStart) || 0;
    const end = Math.max(start + 0.1, Number(item.timelineEnd) || start + 0.1);
    const sourceIn = Number(item.sourceIn) || 0;
    const sourceOut = Math.max(sourceIn + 0.1, Number(item.sourceOut) || sourceIn + itemDuration(item));
    return {
      ...ensureItemVersionFields(item),
      sourceIn,
      sourceOut,
      timelineStart: Math.max(0, start),
      timelineEnd: end,
      speed: Math.max(0.1, Number(item.speed) || 1),
    };
  }

  async function undo() {
    if (!history.length || !activeTimeline) {
      return;
    }
    const edit = history[history.length - 1];
    if (!await applyHistoryEdit(invertTimelineEdit(edit))) return;
    setHistory((items) => items.slice(0, -1));
    setFuture((items) => [edit, ...items]);
  }

  async function applyHistoryEdit(edit) {
    const applied = applyTimelineEdit(activeTimeline, edit);
    if (applied.conflicts.length) {
      const names = applied.conflicts.map((c) => c.label).join(", ");
      if (!await appConfirm({ title: "Resolve undo conflict", message: `These clips changed since this edit: ${names}.`, confirmLabel: "Apply my edit", cancelLabel: "Keep current clips" })) return false;
      if (liveTimelineRef.current?.id !== activeTimeline.id) return false;
      setActiveTimeline(applyTimelineEdit(liveTimelineRef.current, edit, { force: true }).timeline);
    } else setActiveTimeline(applied.timeline);
    return true;
  }

  async function redo() {
    if (!future.length || !activeTimeline) return;
    const edit = future[0];
    if (!await applyHistoryEdit(edit)) return;
    setFuture((items) => items.slice(1));
    setHistory((items) => [...items, edit]);
  }

  function trimSelected(event) {
    event.preventDefault();
    const form = new FormData(event.currentTarget);
    const sourceIn = Number(form.get("sourceIn"));
    const sourceOut = Number(form.get("sourceOut"));
    const measured = Number(selectedAsset?.file?.duration);
    if (!Number.isFinite(sourceIn) || !Number.isFinite(sourceOut) || sourceIn < 0 || sourceOut - sourceIn < 0.1 || (measured > 0 && sourceOut > measured)) {
      setTimelineNotice("Choose a source range of at least 0.1 seconds within the selected take.");
      return;
    }
    commit({ ...activeTimeline, tracks: activeTimeline.tracks.map((track) => ({ ...track,
      items: track.items.map((item) => item.id === selectedItemId ? { ...item, sourceIn, sourceOut,
        timelineEnd: item.timelineStart + (sourceOut - sourceIn) / (item.speed || 1) } : item),
    })) });
    const pictureEnd = selectedItem.timelineStart + (sourceOut - sourceIn) / (selectedItem.speed || 1);
    const runId = selectedItem.filmHarness?.runId;
    const shotId = selectedItem.filmHarness?.shotId;
    const linkedAudioNeedsAdjustment = Boolean(runId && shotId) && activeTimeline.tracks.some((track) => track.kind === "audio" && track.items.some((item) =>
      item.filmHarness?.runId === runId && item.filmHarness?.shotId === shotId && Number(item.timelineEnd) > pictureEnd));
    setTimelineNotice(linkedAudioNeedsAdjustment
      ? "Trim applied and linked audio kept its placement. Adjust the linked audio ending past the new picture cut."
      : "Trim applied. Other clips and audio keep their positions.");
  }

  function editSelectedAudio(event) {
    event.preventDefault();
    if (!selectedItem || selectedTrack?.kind !== "audio") return;
    const form = new FormData(event.currentTarget);
    const sourceIn = Number(form.get("sourceIn"));
    const sourceOut = Number(form.get("sourceOut"));
    const timelineStart = Number(form.get("timelineStart"));
    const volume = Number(form.get("volume"));
    const trackGain = Number(form.get("trackGain"));
    const fadeInSeconds = Number(form.get("fadeInSeconds"));
    const fadeOutSeconds = Number(form.get("fadeOutSeconds"));
    const measured = Number(selectedAsset?.file?.duration);
    if (![sourceIn, sourceOut, timelineStart, volume, trackGain, fadeInSeconds, fadeOutSeconds].every(Number.isFinite)
      || sourceIn < 0 || sourceOut - sourceIn < 0.1 || timelineStart < 0 || volume < 0 || volume > 2
      || trackGain < 0 || trackGain > 4 || fadeInSeconds < 0 || fadeOutSeconds < 0
      || (measured > 0 && sourceOut > measured)) {
      setTimelineNotice("Choose valid audio placement, trim, fades, clip gain from 0 to 2, and track gain from 0 to 4.");
      return;
    }
    const span = sourceOut - sourceIn;
    commit({
      ...activeTimeline,
      tracks: activeTimeline.tracks.map((track) => track.id === selectedTrack.id ? {
        ...track,
        gain: trackGain,
        muted: form.get("muted") === "on",
        items: track.items.map((item) => item.id === selectedItem.id ? {
          ...item,
          sourceIn,
          sourceOut,
          timelineStart,
          timelineEnd: timelineStart + span,
          volume,
          fadeInSeconds: Math.min(fadeInSeconds, span),
          fadeOutSeconds: Math.min(fadeOutSeconds, span),
        } : item),
      } : track),
    });
    setTimelineNotice("Audio placement and mix controls applied. Save before exporting.");
  }

  function moveSelected(direction) {
    const track = activeTimeline.tracks.find((t) => t.items.some((i) => i.id === selectedItemId));
    if (!track) return;
    const ordered = [...track.items].sort((a, b) => a.timelineStart - b.timelineStart);
    const index = ordered.findIndex((i) => i.id === selectedItemId);
    if (index + direction < 0 || index + direction >= ordered.length) return;
    [ordered[index], ordered[index + direction]] = [ordered[index + direction], ordered[index]];
    let cursor = Math.min(...ordered.map((i) => i.timelineStart));
    const shifts = new Map();
    const items = ordered.map((item) => {
      const span = item.timelineEnd - item.timelineStart;
      if (item.filmHarness?.runId && item.filmHarness?.shotId) shifts.set(`${item.filmHarness.runId}:${item.filmHarness.shotId}`, cursor - item.timelineStart);
      const moved = { ...item, timelineStart: cursor, timelineEnd: cursor + span };
      cursor += span; return moved;
    });
    commit({ ...activeTimeline, tracks: activeTimeline.tracks.map((current) => current.id === track.id ? { ...current, items } : {
      ...current, items: current.items.map((item) => {
        const delta = current.kind === "audio" ? shifts.get(`${item.filmHarness?.runId}:${item.filmHarness?.shotId}`) : undefined;
        return delta === undefined ? item : { ...item, timelineStart: item.timelineStart + delta, timelineEnd: item.timelineEnd + delta };
      }),
    }) });
  }

  function addAssetToTrack(asset, trackId = MAIN_TRACK_ID) {
    if (!activeTimeline) {
      return;
    }
    const isAudio = assetCanRenderAsAudio(asset);
    const isStill = !isAudio && asset.type !== "video" && assetCanRenderAsImage(asset);
    let tracks = activeTimeline.tracks;
    let track = isAudio
      ? tracks.find((item) => item.id === trackId && item.kind === "audio") ?? tracks.find((item) => item.kind === "audio")
      : tracks.find((item) => item.id === trackId) ?? tracks[0];
    if (isAudio && !track) {
      track = { id: `track_audio_${crypto.randomUUID().replaceAll("-", "")}`, name: "Audio 1", kind: "audio", role: "sound", gain: 1, locked: false, muted: false, items: [] };
      tracks = [...tracks, track];
    }
    const start = isAudio ? Math.max(0, timelinePlayhead) : Math.max(0, ...track.items.map((item) => item.timelineEnd));
    const sourceDuration = Number(asset.file?.duration) || 4;
    const durationSeconds = isStill ? 4 : sourceDuration;
    const item = normalizeTimelineItem({
      id: `item_${crypto.randomUUID().replaceAll("-", "")}`,
      trackId: track.id,
      assetId: asset.id,
      type: isAudio ? "audio" : isStill ? "image" : "video",
      displayName: asset.displayName,
      sourceIn: 0,
      sourceOut: Math.max(0.1, sourceDuration),
      timelineStart: start,
      timelineEnd: start + Math.max(0.1, durationSeconds),
      speed: 1,
      fit: "fit",
      volume: 1,
      fadeInSeconds: 0,
      fadeOutSeconds: 0,
      versionAssetIds: [asset.id],
      currentVersionAssetId: asset.id,
      versionHistory: [{ assetId: asset.id, createdAt: null, source: "original", jobId: null, note: null }],
      transitionIn: { id: `transition_${crypto.randomUUID().replaceAll("-", "")}`, type: "cut", duration: 0 },
      transitionOut: { id: `transition_${crypto.randomUUID().replaceAll("-", "")}`, type: "cut", duration: 0 },
    });
    commit({
      ...activeTimeline,
      tracks: tracks.map((current) =>
        current.id === track.id ? { ...current, items: [...current.items, item] } : current,
      ),
    });
    selectItem(item);
  }

  function addAudioTrack() {
    if (!activeTimeline) {
      return;
    }
    const count = activeTimeline.tracks.filter((track) => track.kind === "audio").length;
    const newTrack = {
      id: `track_audio_${crypto.randomUUID().replaceAll("-", "")}`,
      name: `Audio ${count + 1}`,
      kind: "audio",
      // Mirrors project_store/timelines.rs `default_timeline_tracks` (sc-22712). The server defaults both if
      // they are absent; writing them keeps the shape the client saves identical to the one it
      // reads back, so a round trip through the editor never looks like a change.
      role: "sound",
      gain: 1,
      locked: false,
      muted: false,
      items: [],
    };
    commit({ ...activeTimeline, tracks: [...activeTimeline.tracks, newTrack] });
    // sc-22712 wired the export's audio mix: every non-muted audio track is now mixed into the MP4
    // at its own gain. Placing clips on the track from the editor is still sc-12807's scope.
    setTimelineNotice("Audio track added. Non-muted audio tracks are mixed into the MP4 export.");
  }

  function removeSelectedItem() {
    if (!activeTimeline || !selectedItemId) {
      return;
    }
    commit({
      ...activeTimeline,
      tracks: activeTimeline.tracks.map((track) => ({
        ...track,
        items: track.items.filter((item) => item.id !== selectedItemId),
      })),
    });
    setSelectedItemId(null);
    setSelectionKind(null);
  }

  function rippleCloseGap(gap) {
    if (!activeTimeline || !gap) {
      return;
    }
    const shift = Number(gap.rightItem.timelineStart) - Number(gap.leftItem.timelineEnd);
    if (shift <= 0) {
      return;
    }
    commit({
      ...activeTimeline,
      tracks: activeTimeline.tracks.map((track) => {
        if (track.id !== gap.rightItem.trackId) {
          return track;
        }
        return {
          ...track,
          items: track.items.map((item) =>
            Number(item.timelineStart) >= Number(gap.rightItem.timelineStart)
              ? { ...item, timelineStart: item.timelineStart - shift, timelineEnd: item.timelineEnd - shift }
              : item,
          ),
        };
      }),
    });
    setSelectedGap(null);
    setSelectionKind(null);
  }

  // ---- selection ----
  function selectItem(item) {
    setSelectedItemId(item.id);
    setSelectionKind(trackKindById.get(item.trackId) === "audio" ? "audio" : "clip");
    setSelectedGap(null);
    setSelectedMarker(null);
    setPlayheadSeconds(audioPlan.toPictureTime(Number(item.timelineStart) || 0));
    setIsPlaying(false);
    setTimelineNotice("");
  }
  function selectStoryboardKey(clip) {
    selectItem(clip);
  }
  function selectKeyframe(item) {
    setSelectedItemId(item.id);
    setSelectionKind("key");
    setSelectedGap(null);
    setPlayheadSeconds(audioPlan.toPictureTime(Number(item.timelineStart) || 0));
    setIsPlaying(false);
  }
  function selectGap(gap) {
    setSelectedGap(gap);
    setSelectionKind("gap");
    setSelectedItemId(null);
    setSelectedMarker(null);
    setPlayheadSeconds(audioPlan.toPictureTime(Number(gap.leftItem.timelineEnd) || 0));
    setIsPlaying(false);
  }
  function selectMarker(marker) {
    setSelectedMarker(marker);
    setSelectionKind("marker");
    setPlayheadSeconds(audioPlan.toPictureTime(Number(marker.time) || 0));
  }

  function stepClip(direction) {
    if (!mainClips.length) {
      return;
    }
    const index = mainClips.findIndex((item) => item.id === selectedItemId);
    const nextIndex = index === -1 ? 0 : Math.min(mainClips.length - 1, Math.max(0, index + direction));
    selectItem(mainClips[nextIndex]);
  }

  // ---- generation context ----
  function generationContext(action, item, extra = {}) {
    return {
      action,
      timelineId: activeTimeline.id,
      timelineName: activeTimeline.name,
      itemId: item.id,
      trackId: item.trackId,
      sourceAssetId: item.assetId,
      sourceTimestamp: sourceTimestampAtPlayhead(item, timelinePlayhead),
      ...extra,
    };
  }

  async function extractFrame() {
    if (!selectedItem || selectedItem.type !== "video") {
      setTimelineNotice("Select a video clip before extracting a frame.");
      return;
    }
    const job = await extractTimelineFrame({ timeline: activeTimeline, item: selectedItem, playheadSeconds: timelinePlayhead, intendedUse: "reuse" });
    if (job) {
      setTimelineNotice("Frame extraction queued.");
    }
  }

  async function extendSelectedClip() {
    if (!selectedItem || selectedItem.type !== "video") {
      setTimelineNotice("Select a video clip before extending.");
      return;
    }
    const base = gen.buildBasePayload();
    if (!base) {
      setTimelineNotice("Choose an available video model before generating.");
      return;
    }
    const job = await queueTimelineVideoJob({
      ...base,
      mode: "extend_clip",
      sourceClipAssetId: selectedItem.assetId,
      advanced: {
        ...base.advanced,
        timelineAction: "extend",
        timelineContext: generationContext("extend", selectedItem, {
          endpointTimestamp: Number(selectedItem.sourceOut) || sourceTimestampAtPlayhead(selectedItem, selectedItem.timelineEnd),
          timelineStart: Number(selectedItem.timelineEnd),
        }),
      },
    });
    if (job) {
      setTimelineNotice("Extension job queued. The new clip lands after the selection when it completes.");
    }
  }

  async function replaceSelectedItem({ variation = false } = {}) {
    if (!selectedItem) {
      return;
    }
    const isStill = selectedItem.type === "image";
    const base = gen.buildBasePayload();
    if (!base) {
      setTimelineNotice("Choose an available video model before generating.");
      return;
    }
    const job = await queueTimelineVideoJob({
      ...base,
      mode: isStill ? "image_to_video" : "extend_clip",
      duration: itemDuration(selectedItem),
      seed: variation ? Math.floor(Math.random() * 1_000_000_000) : base.seed,
      sourceAssetId: isStill ? selectedItem.assetId : null,
      sourceClipAssetId: isStill ? null : selectedItem.assetId,
      advanced: {
        ...base.advanced,
        timelineAction: "replace",
        timelineContext: generationContext("replace", selectedItem),
      },
    });
    if (job) {
      setTimelineNotice(
        variation
          ? "Variation queued with a fresh seed. The prior asset stays in this item's version history."
          : "Replacement job queued. The prior asset stays in this item's version history.",
      );
    }
  }

  async function bridgeGap(gap) {
    const left = gap?.leftItem;
    const right = gap?.rightItem;
    if (!left || left.type !== "video" || !right || right.type !== "video") {
      setTimelineNotice("A bridge needs a video clip on each side of the gap.");
      return;
    }
    const gapSeconds = Number(right.timelineStart) - Number(left.timelineEnd);
    if (gapSeconds <= 0.05) {
      setTimelineNotice("Create space between the clips before generating a bridge.");
      return;
    }
    const base = gen.buildBasePayload();
    if (!base) {
      setTimelineNotice("Choose an available video model before generating.");
      return;
    }
    const job = await queueTimelineVideoJob({
      ...base,
      mode: "video_bridge",
      duration: Number(gapSeconds.toFixed(2)),
      sourceClipAssetId: left.assetId,
      bridgeRightClipAssetId: right.assetId,
      advanced: {
        ...base.advanced,
        timelineAction: "bridge",
        timelineContext: generationContext("bridge", left, {
          rightItemId: right.id,
          rightAssetId: right.assetId,
          leftTimestamp: Number(left.sourceOut) || sourceTimestampAtPlayhead(left, left.timelineEnd),
          rightTimestamp: Number(right.sourceIn) || 0,
          timelineStart: Number(left.timelineEnd),
          timelineEnd: Number(right.timelineStart),
        }),
      },
    });
    if (job) {
      setTimelineNotice("Bridge job queued. The generated clip will land in the gap.");
    }
  }

  function noticeUnsupported(feature) {
    setTimelineNotice(`${feature} isn't wired to a backend yet — tracked in the Video Editor audit (epic 12798).`);
  }

  // ---- timeline switching / creation ----
  async function handleSelectTimeline(nextId) {
    if (nextId === selectedTimelineId) {
      return;
    }
    if (isActiveTimelineDirty?.()) {
      const proceed = await appConfirm({
        title: "Discard timeline edits?",
        message: "You have unsaved timeline edits. Switch timelines and discard them?",
        confirmLabel: "Discard & switch",
        cancelLabel: "Keep editing",
        tone: "danger",
      });
      if (!proceed) {
        return;
      }
    }
    setSelectedTimelineId(nextId);
  }

  async function handleNewTimeline() {
    const count = timelines.length + 1;
    await createTimeline({ name: `Timeline ${count}`, aspectRatio: "16:9", fps: 30 });
    changeMode("timeline");
  }

  // ---- film ↔ timeline hand-off ----
  function changeMode(next) {
    modeChosen.current = true;
    if (next === "film") setIsPlaying(false);
    setMode(next);
  }

  // `target` carries the clip's run and shot so Film opens on the film that delivered it.
  function openFilm(view, target = {}) {
    changeMode("film");
    if (view) setFilmViewRequest({ view, ...target });
  }

  async function openFilmTimeline(timelineId) {
    if (!timelineId) return;
    if (timelineId !== selectedTimelineId) {
      await app.refreshTimelines?.(activeProject.id);
      await handleSelectTimeline(timelineId);
    }
    changeMode("timeline");
  }

  const filmSummary = filmRunSummary(film.draft, film.run);
  const filmOnThisTimeline = Boolean(activeTimeline && film.run?.record?.timeline?.timelineId === activeTimeline.id);
  const filmStatus = film.run?.controllerActive && filmSummary.total
    ? `${filmSummary.renderingShotId ?? "Film"} · ${filmSummary.delivered} of ${filmSummary.total}`
    : null;
  const selectedFilmShotId = selectedItem?.filmHarness?.shotId ?? null;
  const selectedFilmShot = selectedFilmShotId && film.run?.locator?.id === selectedItem.filmHarness.runId
    ? film.draft?.productionPlan?.shots?.find((shot) => shot.id === selectedFilmShotId) ?? null
    : null;
  const pendingShots = [];
  if (filmOnThisTimeline) {
    let cursor = timelineDuration(activeTimeline);
    const placed = new Set(activeTimeline.tracks.flatMap((track) => track.items ?? []).map((item) => item.filmHarness?.shotId).filter(Boolean));
    (film.draft?.productionPlan?.shots ?? []).forEach((shot, index) => {
      const state = filmSummary.states[index];
      // A replacement take lands on the shot's existing clip, not at the end of the cut.
      if ((state !== "rendering" && state !== "queued") || placed.has(shot.id)) return;
      const seconds = Math.max(Number(shot.targetDurationSeconds) || 1, 0.1);
      pendingShots.push({ id: shot.id, seconds, start: cursor, state });
      cursor += seconds;
    });
  }
  const pendingSeconds = pendingShots.reduce((total, shot) => total + shot.seconds, 0);

  // ---- rail contextual header + actions ----
  function buildContextActions() {
    if (selectionKind === "clip" || selectionKind === "key") {
      if (selectedItem?.type === "image") {
        return [
          { id: "animate", disabled: !gen.hasSelectedModel, label: "Animate", primary: true, onClick: () => replaceSelectedItem() },
          { id: "send-video", label: "Send to Video", onClick: () => sendAssetToVideo(selectedAsset, "image_to_video") },
          { id: "variation", disabled: !gen.hasSelectedModel, label: "Variation", onClick: () => replaceSelectedItem({ variation: true }) },
          { id: "extract", label: "Extract frame", disabled: true, onClick: () => extractFrame() },
        ];
      }
      // Accept, reject and replacement takes are gated on the run's saved-cut selection,
      // which only the Film review step reads; the rail hands off instead of guessing.
      const filmTarget = { runId: selectedItem?.filmHarness?.runId, shotId: selectedFilmShotId };
      const filmActions = selectedFilmShotId && selectionKind === "clip" ? [
        { id: "film-review", label: "Review this shot", primary: true, onClick: () => openFilm("review", filmTarget) },
        { id: "film-shot", label: "Edit shot plan", onClick: () => openFilm("shots", filmTarget) },
      ] : [];
      return [
        ...filmActions,
        { id: "extend", disabled: !gen.hasSelectedModel, label: "Extend clip", primary: !filmActions.length, onClick: extendSelectedClip },
        { id: "regenerate", disabled: !gen.hasSelectedModel, label: "Regenerate", onClick: () => replaceSelectedItem() },
        { id: "extract", label: "Extract frame", onClick: extractFrame },
        { id: "variation", disabled: !gen.hasSelectedModel, label: "Variation", onClick: () => replaceSelectedItem({ variation: true }) },
      ];
    }
    if (selectionKind === "gap") {
      return [
        { id: "bridge", disabled: !gen.hasSelectedModel, label: "Generate bridge", primary: true, onClick: () => bridgeGap(selectedGap) },
        { id: "fill", disabled: !gen.hasSelectedModel, label: "Generate to fill", onClick: () => bridgeGap(selectedGap) },
        { id: "ripple", label: "Ripple close gap", onClick: () => rippleCloseGap(selectedGap) },
      ];
    }
    if (selectionKind === "audio") {
      return [
        { id: "music", label: "Regenerate music", primary: true, disabled: true, onClick: () => noticeUnsupported("Audio generation") },
        { id: "match", label: "Match to cut", disabled: true, onClick: () => noticeUnsupported("Match to cut") },
        { id: "vo", label: "Voiceover", disabled: true, onClick: () => noticeUnsupported("Voiceover") },
        { id: "duck", label: "Ducking", disabled: true, onClick: () => noticeUnsupported("Ducking") },
      ];
    }
    return [];
  }

  const contextActions = buildContextActions();
  const primaryAction = contextActions.find((action) => action.primary && !action.disabled);

  function railHeader() {
    if (selectionKind === "gap" && selectedGap) {
      const seconds = (Number(selectedGap.rightItem.timelineStart) - Number(selectedGap.leftItem.timelineEnd)).toFixed(1);
      return { eyebrow: "GAP", title: `${seconds}s gap` };
    }
    if (selectionKind === "audio") {
      return { eyebrow: "AUDIO", title: selectedItem?.displayName ?? "Audio clip" };
    }
    if (selectionKind === "key") {
      return { eyebrow: "KEYFRAME", title: selectedItem?.displayName ?? "Key image" };
    }
    if (selectionKind === "marker" && selectedMarker) {
      return { eyebrow: "MARKER", title: selectedMarker.label };
    }
    if (selectionKind === "clip" && selectedItem && selectedFilmShotId) {
      const state = film.run?.locator?.id === selectedItem.filmHarness.runId ? ` · ${FILM_SHOT_STATE_LABELS[filmShotState(selectedFilmShotId, film.run)].toUpperCase()}` : "";
      const attempts = film.run?.locator?.id === selectedItem.filmHarness.runId
        ? film.run.record?.shots?.find((shot) => shot.shotId === selectedFilmShotId)?.attempts ?? []
        : [];
      const details = [
        selectedFilmShot?.framing ? ["Framing", selectedFilmShot.framing] : null,
        selectedFilmShot?.targetDurationSeconds ? ["Planned", `${selectedFilmShot.targetDurationSeconds}s`] : null,
        ["Run", selectedItem.filmHarness.runId],
        ...attempts.map((attempt, index) => [
          `Attempt ${attempt.attempt ?? index + 1}`,
          attempt.take?.assetId === selectedItem.assetId ? "in cut" : attempt.take ? "delivered" : String(attempt.status ?? "pending").replaceAll("_", " "),
        ]),
      ].filter(Boolean);
      return { eyebrow: `FILM SHOT · ${selectedFilmShotId}${state}`, title: selectedFilmShot?.beat || selectedItem.displayName, details };
    }
    if (selectionKind === "clip" && selectedItem) {
      const eyebrow = isSelectedAi ? "VIDEO · AI CLIP" : selectedItem.type === "image" ? "IMAGE CLIP" : "VIDEO CLIP";
      return { eyebrow, title: selectedItem.displayName };
    }
    return { eyebrow: "NO SELECTION", title: activeTimeline?.name ?? "Timeline" };
  }

  function toggleMap(setter, key) {
    if (!key) {
      return;
    }
    setter((current) => ({ ...current, [key]: !current[key] }));
  }

  function toggleTrackMute(trackId) {
    if (!trackId) return;
    commit({ ...activeTimeline, tracks: activeTimeline.tracks.map((track) => track.id === trackId ? { ...track, muted: !track.muted } : track) });
  }

  if (!activeProject) {
    return (
      <section className="ve-editor ve-editor-empty">
        <div className="empty-panel">
          Open a project before assembling a timeline.{" "}
          <HelpLink topic="workspaces">About workspaces</HelpLink>
        </div>
        <EditorGuides />
      </section>
    );
  }

  const modeSwitch = <><EditorModeSwitch mode={mode} onChange={changeMode} /><EditorGuides /></>;
  const filmWorkspace = (
    <FilmWorkspace
      screenActive={screenActive}
      mode={mode}
      modeSwitch={modeSwitch}
      blankTimelineLabel={timelines?.length ? "Open Timeline" : "New timeline"}
      onEngage={engageFilm}
      onFilmChange={acceptFilm}
      onNewTimeline={timelines?.length ? () => openFilmTimeline(activeTimeline?.id ?? timelines[0].id) : handleNewTimeline}
      showStart={!activeTimeline}
      onOpenTimeline={openFilmTimeline}
      viewRequest={filmViewRequest}
    />
  );

  if (!activeTimeline) {
    return (
      <section className="ve-editor">
        {filmWorkspace}
        {mode === "timeline" ? <>
          <div className="ve-toolbar">{modeSwitch}</div>
          <div className="empty-panel">
            <p>
              Create a timeline to start editing, or switch to Film to start from a script.{" "}
              <HelpLink anchor="timeline-mode" topic="video-editor" />
            </p>
            <button className="ve-generate" onClick={handleNewTimeline} type="button">
              New timeline
            </button>
          </div>
        </> : null}
      </section>
    );
  }

  const aspectClass = `ve-aspect-${activeTimeline.aspectRatio.replace(":", "-")}`;
  const generateSummary = `${gen.duration}s · ${gen.resolution} · ${gen.fps}fps · queues to your GPU`;

  return (
    <section className="ve-editor">
      {filmWorkspace}
      {mode === "timeline" ? <>
      <EditorToolbar
        filmStatus={filmStatus}
        modeSwitch={modeSwitch}
        onOpenFilm={() => openFilm()}
        canRedo={future.length > 0}
        canUndo={history.length > 0}
        durationTimecode={formatTimecode(duration, activeTimeline.fps)}
        exportDisabled={!activeTimeline.tracks.some((track) => track.items.length)}
        onExport={() => exportTimeline(activeTimeline, { resolution: activeTimeline.height, fps: activeTimeline.fps })}
        onNewTimeline={handleNewTimeline}
        onRedo={redo}
        onSave={() => saveTimeline(activeTimeline)}
        onSelectTimeline={handleSelectTimeline}
        onUndo={undo}
        saveDisabled={!activeTimeline}
        onZoomIn={() => setZoom((z) => Math.min(ZOOM_MAX, +(z + ZOOM_STEP).toFixed(2)))}
        onZoomOut={() => setZoom((z) => Math.max(ZOOM_MIN, +(z - ZOOM_STEP).toFixed(2)))}
        projectName={activeTimeline.name}
        selectedTimelineId={selectedTimelineId}
        subLabel={`timeline · ${activeTimeline.aspectRatio} · ${activeTimeline.fps}fps`}
        timecode={formatTimecode(playheadSeconds, activeTimeline.fps)}
        timelines={timelines}
        zoomPct={`${Math.round(zoom * 100)}%`}
      />

      {Object.entries(activeTimeline.generationTrimConflicts ?? {}).map(([jobId, conflict]) => (
        <div className="ve-notice" role="alert" key={jobId}>
          <p>The replacement for {conflict.itemId} is {conflict.newDuration}s; the saved trim is {conflict.sourceIn}–{conflict.sourceOut}s.</p>
          {(conflict.choices ?? []).map((choice) => <button key={choice} type="button" onClick={() => resolveTimelineTrim(null, jobId, choice)}>
            {choice === "clamp" ? "Keep in-point, shorten end" : choice === "reset" ? "Use full new take" : "Keep current take"}
          </button>)}
        </div>
      ))}
      {Object.entries(activeTimeline.filmAssembly?.runs ?? {}).flatMap(([runId, run]) =>
        Object.entries(run.trimConflicts ?? {}).map(([shotId, conflict]) => (
          <div className="ve-notice" role="alert" key={`${runId}:${shotId}`}>
            <p>{shotId}: the new take is {conflict.newDuration}s; your trim is {conflict.sourceIn}–{conflict.sourceOut}s. Choose how to use this take.</p>
            {(conflict.choices ?? []).map((choice) => <button key={choice} type="button" onClick={() => resolveTimelineTrim(runId, shotId, choice)}>
              {choice === "clamp" ? "Keep in-point, shorten end" : choice === "reset" ? "Use full new take" : "Keep current take"}
            </button>)}
          </div>
        )),
      )}

      <TimelineAudio key={activeTimeline.id} ref={timelineAudioRef} plan={audioPlan} assetsById={assetsById}
        time={playheadSeconds} playing={isPlaying && screenActive} onError={handleAudioPreviewError} />
      <div className="ve-upper">
        <MediaBin assets={binAssets} onAddToTrack={(asset) => addAssetToTrack(asset)} onPreview={(asset) => setPreviewAsset(asset, binAssets)} />
        <ProgramMonitor
          aspectClass={aspectClass}
          clipLabel={monitorItem ? `${monitorItem.displayName}${isSelectedAi ? " · AI" : ""}` : null}
          isAi={isSelectedAi}
          isPlaying={isPlaying}
          onNext={() => stepClip(1)}
          onPrev={() => stepClip(-1)}
          onTogglePlay={togglePreviewPlayback}
          resolutionLabel={`${activeTimeline.width} × ${activeTimeline.height}`}
          selectedAsset={monitorAsset}
          canPlayTimeline={duration > 0}
          previewVideoRef={previewVideoRef}
        />
        <GenerationRail
          contextActions={contextActions}
          gen={gen}
          generateDisabled={!activeTimeline || !primaryAction}
          generateSummary={generateSummary}
          header={railHeader()}
          onGenerate={() => (primaryAction ? primaryAction.onClick() : setTimelineNotice("Select a clip or gap to generate."))}
        />
      </div>

      {assets.filter((asset) => asset.recipe?.normalizedSettings?.timelineId === activeTimeline.id).sort((a, b) => String(b.createdAt).localeCompare(String(a.createdAt))).slice(0, 1).map((asset) => (
        <p className="ve-notice" key={asset.id}>{Number.isInteger(asset.recipe.normalizedSettings.timelineRevision) && asset.recipe.normalizedSettings.timelineRevision === activeTimeline.revision && !isActiveTimelineDirty?.() ? "Latest export matches this saved timeline." : "Latest export is stale. Export again when your edits are ready."}</p>
      ))}
      {timelineNotice ? <p className="ve-notice">{timelineNotice}</p> : null}
      {Object.values(trackSoloed).some(Boolean) ? <p className="ve-notice">Solo is an audition control. Export includes all unmuted tracks.</p> : null}

      {selectedItem?.type === "video" ? <form className="ve-notice" onSubmit={trimSelected} key={`${selectedItem.id}:${selectedItem.sourceIn}:${selectedItem.sourceOut}`} aria-label="Edit selected clip">
        <label>Source in (seconds) <input name="sourceIn" type="number" min="0" step="any" defaultValue={selectedItem.sourceIn} required /></label>
        <label>Source out (seconds) <input name="sourceOut" type="number" min="0.1" step="any" defaultValue={selectedItem.sourceOut} required /></label>
        <button type="submit">Apply trim</button>
        <button type="button" onClick={() => moveSelected(-1)}>Move clip earlier</button>
        <button type="button" onClick={() => moveSelected(1)}>Move clip later</button>
      </form> : null}

      {selectedItem?.type === "audio" && selectedTrack ? <form className="ve-notice ve-audio-inspector" onSubmit={editSelectedAudio} key={`${selectedItem.id}:${selectedItem.sourceIn}:${selectedItem.sourceOut}:${selectedItem.timelineStart}`} aria-label="Edit selected audio">
        <label>Timeline start <input name="timelineStart" type="number" min="0" step="any" defaultValue={selectedItem.timelineStart} required /></label>
        <label>Source in <input name="sourceIn" type="number" min="0" step="any" defaultValue={selectedItem.sourceIn} required /></label>
        <label>Source out <input name="sourceOut" type="number" min="0.1" step="any" defaultValue={selectedItem.sourceOut} required /></label>
        <label>Clip gain <input name="volume" type="number" min="0" max="2" step="0.01" defaultValue={selectedItem.volume ?? 1} required /></label>
        <label>Fade in <input name="fadeInSeconds" type="number" min="0" step="any" defaultValue={selectedItem.fadeInSeconds ?? 0} required /></label>
        <label>Fade out <input name="fadeOutSeconds" type="number" min="0" step="any" defaultValue={selectedItem.fadeOutSeconds ?? 0} required /></label>
        <label>Track gain <input name="trackGain" type="number" min="0" max="4" step="0.01" defaultValue={selectedTrack.gain ?? 1} required /></label>
        <label><input name="muted" type="checkbox" defaultChecked={Boolean(selectedTrack.muted)} /> Mute track</label>
        <button type="submit">Apply audio edit</button>
        <button type="button" onClick={removeSelectedItem}>Remove audio</button>
      </form> : null}

      <StoryboardStrip
        assetsById={assetsById}
        clips={mainClips}
        fps={activeTimeline.fps}
        onAddKey={() => noticeUnsupported("Storyboard key images")}
        onSelectKey={selectStoryboardKey}
        selectedItemId={selectedItemId}
      />

      <Timeline
        assetsById={assetsById}
        duration={timelineDuration(activeTimeline) + pendingSeconds}
        pendingShots={pendingShots}
        markers={markers}
        onAddAudioTrack={addAudioTrack}
        onScrub={(seconds) => {
          setIsPlaying(false);
          setPlayheadSeconds(audioPlan.toPictureTime(seconds));
        }}
        onSelectGap={selectGap}
        onSelectItem={selectItem}
        onSelectKey={(item) => selectKeyframe(item)}
        onSelectMarker={selectMarker}
        onToggleMute={toggleTrackMute}
        onToggleSnap={() => setSnap((value) => !value)}
        onToggleSolo={(id) => toggleMap(setTrackSoloed, id)}
        onToggleVisible={(id) => toggleMap(setTrackVisible, id)}
        onZoomIn={() => setZoom((z) => Math.min(ZOOM_MAX, +(z + ZOOM_STEP).toFixed(2)))}
        onZoomOut={() => setZoom((z) => Math.max(ZOOM_MIN, +(z - ZOOM_STEP).toFixed(2)))}
        playheadSeconds={timelinePlayhead}
        selectedGapId={selectedGap?.id}
        selectedItemId={selectedItemId}
        snap={snap}
        timeline={activeTimeline}
        trackMuted={Object.fromEntries((activeTimeline.tracks ?? []).filter((track) => track.kind === "audio").map((track) => [track.id, Boolean(track.muted)]))}
        trackSoloed={trackSoloed}
        trackVisible={trackVisible}
        zoom={zoom}
      />
      </> : null}
    </section>
  );
}
