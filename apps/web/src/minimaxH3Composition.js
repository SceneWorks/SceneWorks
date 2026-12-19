import { h3ProtectionDefaults, isH3ProjectAssetId, resolveH3Protection } from "./minimaxH3Protection.js";
import { tierQuantize } from "./quantTier.js";

// MiniMax-H3 request composition (SW-6060) — the Video Studio's copy of the shared rule
// `sceneworks_options::h3_composition`, which the API's portable validator, both scheduler claim
// predicates, the MCP tool and the worker run. Both read the same fixture table
// (`crates/sceneworks-options/tests/fixtures/h3_composition_cases.json`), so the studio enables
// Generate for exactly the compositions every other layer accepts.
//
// SceneWorks always states the engine checkpoint from the catalog entry: `minimax_h3` loads the
// base checkpoint, `minimax_h3_ref` the reference one, and a request never moves between them.
// Keyframes, a continuation guide clip, native references and RefMods compose on either
// checkpoint; native image/video/audio references stay on `minimax_h3_ref`. An audio reference
// needs a visual partner: an image, a clip or a contributing RefMod (SW-6062).

export const MINIMAX_H3_BASE_MODEL = "minimax_h3";
export const MINIMAX_H3_REFERENCE_MODEL = "minimax_h3_ref";

// The guide frames a continuation keeps when the request names none (one 17k + 5 clip).
export const MINIMAX_H3_CONTINUATION_DEFAULT_ANCHOR_FRAMES = 22;
export const MINIMAX_H3_FPS = 24;
const MINIMAX_H3_LEGAL_FRAME_COUNTS = [
  124, 141, 158, 175, 192, 209, 226, 243, 260, 277, 294, 311, 328, 345, 362, 379, 396, 413, 430,
  447, 464, 481,
];

// Every guide length the engine keeps whole — one frame, or a 17k + 5 clip — that still leaves a
// frame to generate in the longest supported clip, so the menu offers exactly what the API, MCP
// and worker accept (the per-duration bound is the composition rule below).
export const MINIMAX_H3_GUIDE_LENGTHS = (() => {
  const longest = MINIMAX_H3_LEGAL_FRAME_COUNTS.at(-1);
  const lengths = [1];
  for (let frames = 5; frames < longest; frames += 17) lengths.push(frames);
  return lengths;
})();

const CATALOG_MODES = {
  [MINIMAX_H3_BASE_MODEL]: ["text_to_video", "image_to_video", "first_last_frame", "extend_clip"],
  [MINIMAX_H3_REFERENCE_MODEL]: ["reference_to_video", "extend_clip"],
};

export function isMinimaxH3CatalogModel(model) {
  return Object.hasOwn(CATALOG_MODES, model ?? "");
}

// The checkpoint name SceneWorks records for a catalog entry, or null.
export function minimaxH3CheckpointName(model) {
  return model === MINIMAX_H3_BASE_MODEL ? "base" : model === MINIMAX_H3_REFERENCE_MODEL ? "reference" : null;
}

// The pixel frames the engine keeps of a `supplied`-frame guide (upstream MiniMaxH3AddGuide).
export function minimaxH3GuideKeptFrames(supplied) {
  if (supplied <= 0) return 0;
  if (supplied < 5) return 1;
  return supplied - ((supplied + 17 - 5) % 17);
}

// The H3 frame count a duration renders at (`round(duration · 24)` aligned up the lattice).
export function minimaxH3FramesForDuration(duration) {
  const raw = Math.max(1, Math.round(Number(duration) * MINIMAX_H3_FPS));
  return MINIMAX_H3_LEGAL_FRAME_COUNTS.find((frames) => frames >= raw) ?? MINIMAX_H3_LEGAL_FRAME_COUNTS.at(-1);
}

const present = (value) => typeof value === "string" && value.trim() !== "";
const count = (value) => (Array.isArray(value) ? value.length : 0);

// Upstream's master-retention presets, as `sceneworks_options::ref_mods::RETENTION_PRESETS`.
const RETENTION_PRESETS = {
  fully_preserved: 1.0,
  partially_preserved: 0.7,
  attribute_transfer: 0.4,
  weak_reference: 0.15,
};
const AXIS_DEAD_ZONE = 1e-6;
const SELECTION_KEYS = new Set(["id", "strength", "options", "artifactSha256", "name", "latentSha256"]);

// A `refModIds` entry as the Rust rule parses it (`RefModSelection`, deny_unknown_fields): an
// object with a string id, a numeric strength (default 1) and no unknown key — else not a row.
function parsedSelection(entry) {
  if (!entry || typeof entry !== "object" || Array.isArray(entry)) return null;
  if (Object.keys(entry).some((key) => !SELECTION_KEYS.has(key))) return null;
  if (typeof entry.id !== "string") return null;
  const strength = entry.strength === undefined ? 1 : entry.strength;
  if (typeof strength !== "number") return null;
  const options = entry.options ?? null;
  if (options !== null && (typeof options !== "object" || Array.isArray(options))) return null;
  return { strength, options };
}

// `sceneworks_options::ref_mods::ref_mod_row_contributes`: strength above zero (as f32), the axis
// side its axis value selects (magnitude multiplied in), and a non-zero master retention.
function refModRowContributes(selection, composition) {
  const strength = Math.fround(selection.strength);
  if (!(strength > 0)) return false;
  let row = strength;
  const membership = selection.options?.axis;
  if (membership && typeof membership === "object" && !Array.isArray(membership)) {
    if (typeof membership.axis !== "string" || typeof membership.side !== "string") return false;
    const axis = Array.isArray(composition?.axes)
      ? composition.axes.find((candidate) => candidate?.id === membership.axis)
      : undefined;
    if (typeof axis?.value !== "number") return false;
    const value = Math.fround(axis.value);
    const selected = Math.abs(value) < AXIS_DEAD_ZONE ? null : value > 0 ? "b" : "a";
    if (selected !== membership.side) return false;
    row *= Math.min(Math.abs(value), 1);
  }
  const rawRetention = composition?.retention;
  let retention = 1;
  if (typeof rawRetention === "number") retention = Math.fround(rawRetention);
  else if (typeof rawRetention === "string") retention = RETENTION_PRESETS[rawRetention] ?? 1;
  return row > 0 && Math.min(Math.max(row * retention, 0), 1) > 0;
}

// How many `refModIds` rows contribute under the request's composition — the count the shared
// rule pairs an audio reference with (`contributing_ref_mod_count`).
export function contributingRefModCount(payload) {
  const raw = payload?.refModComposition;
  const composition = raw && typeof raw === "object" && !Array.isArray(raw) ? raw : null;
  return (Array.isArray(payload?.refModIds) ? payload.refModIds : [])
    .map(parsedSelection)
    .filter((selection) => selection && refModRowContributes(selection, composition)).length;
}

function continuationError(model, advanced) {
  const anchorRaw = advanced?.motionAnchorFrames;
  let anchor = MINIMAX_H3_CONTINUATION_DEFAULT_ANCHOR_FRAMES;
  if (anchorRaw !== undefined && anchorRaw !== null) {
    if (typeof anchorRaw !== "number" || !Number.isInteger(anchorRaw) || anchorRaw < 1) {
      return {
        error: `${model}: advanced.motionAnchorFrames must be a whole number of frames (1, or 5, 22, 39, … on the 17k + 5 spacing), got ${JSON.stringify(anchorRaw)}`,
      };
    }
    anchor = anchorRaw;
  }
  const kept = minimaxH3GuideKeptFrames(anchor);
  if (kept !== anchor) {
    return {
      error: `${model}: advanced.motionAnchorFrames ${anchor} is not a MiniMax-H3 guide length — the model keeps 1 frame or a 17k + 5 clip (5, 22, 39, 56, …), so it would silently use only ${kept}. Choose ${kept} or ${kept + 17}.`,
    };
  }
  const trim = advanced?.trimOverlap;
  if (trim !== undefined && trim !== null && typeof trim !== "boolean") {
    return { error: `${model}: advanced.trimOverlap must be true or false, got ${JSON.stringify(trim)}` };
  }
  return { anchor };
}

export const MINIMAX_H3_DEFAULT_OVERLAP = 22;
const MINIMAX_H3_DEFAULT_CAPTURE_TAIL = 56;
const H3_CONTINUITY_KEYS = new Set([
  "captureTailFrames", "captureHeadFrames", "overlapFrames", "regenerateFrames", "audioHoldFrames",
  "protection", "endAnchor", "replacesAssetId",
]);
export const MINIMAX_H3_NEW_CAPTURE = { captureHeadFrames: 56 };

// Native carry starts on a whole temporal block. Ordinary Extend also allows a one-frame guide.
export function minimaxH3CarryLengths(frames, tailLimit = Infinity) {
  return MINIMAX_H3_GUIDE_LENGTHS.filter((length) => length >= 5 && length < frames && length <= tailLimit);
}

export function minimaxH3ContinuitySummary(settings, frames) {
  const overlap = settings.overlapFrames ?? MINIMAX_H3_DEFAULT_OVERLAP;
  const regenerate = settings.regenerateFrames ?? 0;
  const retained = overlap - regenerate;
  return {
    overlap,
    regenerate,
    retained,
    netAdded: frames - overlap,
    audioHold: settings.audioHoldFrames ?? retained,
    captureTail: settings.captureTailFrames ??
      minimaxH3CarryLengths(frames, MINIMAX_H3_DEFAULT_CAPTURE_TAIL).at(-1),
  };
}

export function resolveMinimaxH3Continuity(payload, frames, advanced = payload?.advanced) {
  if (!advanced || !Object.hasOwn(advanced, "h3Continuity")) return { settings: null };
  const { model, mode, modelManifestEntry: entry } = payload;
  const settings = advanced.h3Continuity;
  const windowFrames = frames ?? MINIMAX_H3_LEGAL_FRAME_COUNTS.at(-1);
  const fail = (message) => ({ error: `${model}: ${message}` });
  if (!isMinimaxH3CatalogModel(model) || present(entry?.importPlan?.checkpointId)) {
    return fail("Saved continuity requires a catalog MiniMax-H3 video model.");
  }
  if (!CATALOG_MODES[model].includes(mode)) {
    return fail("Saved continuity is unavailable in this mode.");
  }
  // Studio supplies a numeric FPS. The shared fixtures can also exercise worker payload defaults.
  const rawFps = payload.fps;
  const parsedFps = typeof rawFps === "string" && /^\+?\d+$/.test(rawFps.trim()) ? Number(rawFps) : rawFps;
  const defaultFps = entry && Object.keys(entry).length
    ? entry.defaults?.fps ?? 25
    : (Object.hasOwn(payload, "fps") ? 25 : MINIMAX_H3_FPS);
  const fps = Number.isInteger(parsedFps) && parsedFps >= 0 && parsedFps <= 0xffffffff ? parsedFps : defaultFps;
  if (fps !== MINIMAX_H3_FPS) {
    return fail("Saved continuity requires 24 fps.");
  }
  if (settings == null || typeof settings !== "object" || Array.isArray(settings)) {
    return fail("advanced.h3Continuity must be an object.");
  }
  if (Object.keys(settings).some((key) => !H3_CONTINUITY_KEYS.has(key))) {
    return fail("h3Continuity contains an unknown setting.");
  }
  const resolved = minimaxH3ContinuitySummary(settings, windowFrames);
  const fits = (value) => Number.isInteger(value) && value >= 5 && (value - 5) % 17 === 0 && value < windowFrames;
  if (!fits(resolved.captureTail)) {
    return fail("Choose a saved motion length of 5, 22, 39, … frames shorter than the render.");
  }
  const linked = mode === "extend_clip";
  const options = { captureTailFrames: resolved.captureTail };
  if (settings.captureHeadFrames != null) {
    if (!fits(settings.captureHeadFrames)) return fail("Choose a saved opening shorter than the render on the 17n + 5 frame grid.");
    options.captureHeadFrames = settings.captureHeadFrames;
  }
  if (settings.replacesAssetId != null) {
    if (!isH3ProjectAssetId(settings.replacesAssetId)) return fail("Choose the saved take to regenerate.");
    options.replacesAssetId = settings.replacesAssetId;
  }
  if (linked) {
    if (!present(payload.sourceClipAssetId)) {
      return fail("Linked continuation needs a source clip. Choose a saved linked take or use ordinary Extend.");
    }
    if (advanced.timelineAction === "extend") {
      return fail("Generate the linked take in Video Studio. Automatic Timeline Extend needs a trimmed clip.");
    }
    if (!fits(resolved.overlap)) {
      return fail("Choose an overlap of 5, 22, 39, … frames shorter than the render.");
    }
    if (!Number.isInteger(resolved.regenerate) || resolved.regenerate < 0 ||
        resolved.regenerate % 17 !== 0 || resolved.regenerate >= resolved.overlap) {
      return fail("Regenerated frames must be a multiple of 17 shorter than the overlap.");
    }
    if (!Number.isInteger(resolved.audioHold) || resolved.audioHold < 0 || resolved.audioHold > resolved.overlap) {
      return fail("Audio hold must be a whole number of frames from zero through the overlap.");
    }
    options.overlapFrames = resolved.overlap;
    options.regenerateFrames = resolved.regenerate;
    options.audioHoldFrames = resolved.audioHold;
  } else if (["overlapFrames", "regenerateFrames", "audioHoldFrames"].some((key) => settings[key] != null)) {
    return fail("Overlap, regeneration and audio hold apply only to a linked continuation.");
  }
  const planes = (frames) => Math.floor((frames - 5) / 17) * 5 + 2;
  const heldPlanes = linked ? planes(resolved.retained) : 0;
  const end = settings.endAnchor;
  if (end != null) {
    if (typeof end !== "object" || Array.isArray(end) ||
        Object.keys(end).some((key) => !["assetId", "frames", "audioHoldFrames"].includes(key)) ||
        !isH3ProjectAssetId(end.assetId) || !fits(end.frames)) {
      return fail("Choose a saved closing take and a valid length on the 17n + 5 frame grid.");
    }
    const audioHoldFrames = end.audioHoldFrames ?? 0;
    if (!Number.isInteger(audioHoldFrames) || audioHoldFrames < 0 || audioHoldFrames > end.frames) {
      return fail("Closing audio hold must be between zero and the closing anchor’s length.");
    }
    if (heldPlanes + planes(end.frames) > planes(windowFrames) ||
        (linked && audioHoldFrames > 0 && resolved.audioHold + end.frames > windowFrames)) {
      return fail("Shorten the opening or closing hold so they leave separate frame and audio ranges.");
    }
    options.endAnchor = { assetId: end.assetId, frames: end.frames, audioHoldFrames };
  }
  const protection = resolveH3Protection(settings.protection, {
    steps: advanced.steps ?? payload.effectiveSteps ?? 50,
    heldPlanes,
    newPlanes: planes(windowFrames) - heldPlanes - (end ? planes(end.frames) : 0),
    veda: advanced.veda?.enabled === true,
  });
  if (protection.error) return fail(protection.error);
  if (protection.protection) {
    const { attention } = protection.protection;
    if (attention && Math.fround(attention.balance) !== 1 &&
        Math.fround(advanced.nag?.phi) > 0 && Math.fround(advanced.nag?.alpha) > 0) {
      return fail("Turn off NAG or disable selective scene attention to render this take.");
    }
    options.protection = protection.protection;
  }
  return { settings: options };
}

export function minimaxH3InitialLinkedSettings(state) {
  return {
    ...MINIMAX_H3_NEW_CAPTURE,
    overlapFrames: Math.min(MINIMAX_H3_DEFAULT_OVERLAP, state.tailFrames),
    ...(state.hasAudio === false ? { audioHoldFrames: 0 } : {}),
  };
}

export function minimaxH3SavedContinuity(asset) {
  const state = asset?.h3Continuity;
  return [1, 2].includes(state?.version) && Number.isInteger(state.tailFrames) && state.tailFrames >= 5 ? state : null;
}

export function minimaxH3LinkedTier(source) {
  const tier = source?.recipe?.rawAdapterSettings?.minimaxH3Tier ??
    source?.generationSet?.recipe?.rawAdapterSettings?.minimaxH3Tier;
  return typeof tier === "string" && tierQuantize(tier) != null ? tier : null;
}

export function minimaxH3LinkedResolution(source) {
  const { width, height } = source?.file ?? {};
  return Number.isInteger(width) && width > 0 && Number.isInteger(height) && height > 0
    ? `${width}x${height}`
    : null;
}

export function minimaxH3LinkedSourceError({ source, model, settings }) {
  const state = minimaxH3SavedContinuity(source);
  if (!state) {
    return "The source clip has no available saved continuity. Choose a linked take or use ordinary Extend.";
  }
  if (minimaxH3ContinuationModel(source) !== model) {
    return "Choose the same MiniMax-H3 model as the source clip, or use ordinary Extend.";
  }
  if (!minimaxH3LinkedResolution(source)) {
    return "The linked take has no recorded resolution. Choose another linked take or use ordinary Extend.";
  }
  if (!minimaxH3LinkedTier(source)) {
    return "The linked take has no recorded model tier. Re-render it with continuity enabled or use ordinary Extend.";
  }
  const { overlap, audioHold } = minimaxH3ContinuitySummary(settings, state.windowFrames);
  if (state.hasAudio !== true && audioHold !== 0) {
    return "The linked take has no saved audio. Set audio hold to zero or use ordinary Extend.";
  }
  if (overlap > state.tailFrames || overlap >= state.windowFrames) {
    return `The source saved ${state.tailFrames} motion frames. Reduce the overlap or choose another linked take.`;
  }
  return null;
}

export function minimaxH3AnchorAssetError({ settings, source, compatibleAssets, videoAssets, steps }) {
  const { protection, endAnchor, replacesAssetId } = settings;
  const find = (id) => compatibleAssets.find((asset) => asset.id === id);
  const scene = protection?.scene === "replace" ? find(protection.sceneAssetId) : source;
  if (protection?.scene === "replace" && !scene) {
    return "Choose a saved scene take with the same model, tier and resolution.";
  }
  const savedScene = minimaxH3SavedContinuity(scene);
  if (protection?.scene === "replace" && savedScene?.version === 1 &&
      !savedScene.parentAssetId && savedScene.endAnchorAssetId) {
    return "This legacy scene ends on another take's held anchor. Choose another scene or render a scene reset.";
  }
  const anchors = protection ? { ...h3ProtectionDefaults(protection.preset, steps), ...protection } : {};
  if ([anchors.front, anchors.trailing].some((anchor) => anchor?.frame === "tail")) {
    const hasSceneTail = savedScene?.version === 1
      ? !savedScene.parentAssetId && !savedScene.sceneSourceAssetId && !savedScene.endAnchorAssetId
      : savedScene?.hasSceneTail === true;
    if (!hasSceneTail) {
      return "The saved scene has no clean closing frame. Choose an opening anchor or render a scene reset to save a clean closing frame.";
    }
  }
  if (endAnchor) {
    const state = minimaxH3SavedContinuity(find(endAnchor.assetId));
    if (!state || (state.headFrames ?? 0) < endAnchor.frames) {
      return "Choose a compatible end anchor take with enough saved opening frames.";
    }
    if (!state.hasAudio && endAnchor.audioHoldFrames > 0) {
      return "The end anchor has no saved audio. Set its audio hold to zero.";
    }
  }
  if (replacesAssetId) {
    const replaced = minimaxH3SavedContinuity(videoAssets.find((asset) => asset.id === replacesAssetId));
    if (!replaced || (replaced.parentAssetId ?? null) !== (source?.id ?? null)) {
      return "This replacement needs the original parent. Restore it or clear replacement.";
    }
  }
  return null;
}

// The actionable refusal for a catalog H3 request, or null to admit. `frames` is the rendered
// frame count when known; null judges the frame-independent half only. `guide` carries the
// continuation knobs (`motionAnchorFrames`, `trimOverlap`) — the request's `advanced` map unless
// the caller passes them separately.
export function minimaxH3CompositionError(payload, frames = null, guide = payload?.advanced) {
  const model = payload?.model;
  const continuity = resolveMinimaxH3Continuity(payload, frames, guide);
  if (continuity.error) return continuity.error;
  if (!isMinimaxH3CatalogModel(model)) return null;
  const mode = payload.mode ?? "";
  const referenceEntry = model === MINIMAX_H3_REFERENCE_MODEL;
  const modes = CATALOG_MODES[model];
  if (!modes.includes(mode)) {
    return `${model} does not serve the "${mode}" mode — it serves ${modes.join(", ")}.`;
  }
  if (present(payload.bridgeRightClipAssetId)) {
    return `${model} has no bridge mode: bridgeRightClipAssetId is not a MiniMax-H3 input.`;
  }
  const images = count(payload.referenceAssetIds);
  const clips = count(payload.sourceClipAssetIds);
  const audio = count(payload.referenceAudioAssetIds);
  const native = images + clips + audio;
  if (native > 0 && !referenceEntry) {
    return `${model} loads the base checkpoint, which cannot take native image, video or audio references (${native} supplied). Use minimax_h3_ref, or send the identity as a RefMod, which works on either entry.`;
  }
  if (native > 0 && images + clips + contributingRefModCount(payload) === 0) {
    return `${model}: an audio reference must be paired with at least one image or video reference or a contributing RefMod — a waveform never reaches the visual conditioner on its own.`;
  }
  const first = present(payload.sourceAssetId);
  const last = present(payload.lastFrameAssetId);
  if (mode === "text_to_video" && (first || last)) {
    return `${model}: text_to_video takes no keyframes; use image_to_video or first_last_frame.`;
  }
  if (mode === "image_to_video" && !first && !last) {
    return `${model}: image_to_video needs a keyframe (sourceAssetId or lastFrameAssetId).`;
  }
  if (mode === "first_last_frame" && !(first && last)) {
    return `${model}: first_last_frame needs both sourceAssetId and lastFrameAssetId.`;
  }
  const clip = present(payload.sourceClipAssetId);
  if (mode !== "extend_clip") {
    return clip
      ? `${model}: sourceClipAssetId continues a clip and needs the extend_clip mode; reference video clips go in sourceClipAssetIds.`
      : null;
  }
  if (!clip) return `${model}: extend_clip needs sourceClipAssetId (the clip to continue).`;
  if (first) {
    return `${model}: a continuation's opening frames come from the source clip, so it takes no sourceAssetId (first frame). A lastFrameAssetId end frame is allowed.`;
  }
  if (continuity.settings) return null;
  const { error, anchor } = continuationError(model, guide);
  if (error) return error;
  if (frames !== null && frames !== undefined && anchor + (last ? 1 : 0) >= frames) {
    return `${model}: the continuation guide keeps ${anchor} source frames, which leaves nothing to generate in a ${frames}-frame clip. Lower the guide length or choose a longer duration.`;
  }
  return null;
}

// How far a continuation's source aspect may differ from the render canvas (relative) before the
// engine's cover-crop would reframe the seam — `MINIMAX_H3_GUIDE_ASPECT_TOLERANCE` in the Rust rule.
export const MINIMAX_H3_GUIDE_ASPECT_TOLERANCE = 0.03;

// The refusal for a continuation whose source clip aspect does not match the canvas, or null.
export function minimaxH3GuideAspectError(model, sourceWidth, sourceHeight, canvasWidth, canvasHeight) {
  if (![sourceWidth, sourceHeight, canvasWidth, canvasHeight].every((value) => Number(value) > 0)) return null;
  const source = sourceWidth / sourceHeight;
  const canvas = canvasWidth / canvasHeight;
  if (Math.abs(source / canvas - 1) <= MINIMAX_H3_GUIDE_ASPECT_TOLERANCE) return null;
  return `${model}: the clip being continued is ${sourceWidth}x${sourceHeight} (${source.toFixed(3)}:1) but the render is ${canvasWidth}x${canvasHeight} (${canvas.toFixed(3)}:1); its frames would be cropped and the shot would reframe at the seam. Render at the resolution closest to the clip's aspect ratio.`;
}

// Whether a library video asset was rendered by a catalog H3 entry, so "Continue clip" can carry
// it forward on the same entry (and therefore the same checkpoint).
export function minimaxH3ContinuationModel(asset) {
  const model = asset?.recipe?.model ?? asset?.generationSet?.recipe?.model;
  return asset?.type === "video" && isMinimaxH3CatalogModel(model) ? model : null;
}
