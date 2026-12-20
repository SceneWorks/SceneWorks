import { quantizeTier } from "./quantTier.js";

export { LTX23_CONTINUITY_MODEL } from "./constants.js";
export const LTX23_AUDIO_RATE = 48_000;
export const LTX23_MAX_FRAMES = 1025;
export const LTX23_CONTINUITY_FPS = [24, 25, 30];
export const LTX23_SCENE_STRENGTH = 0.25;
const LTX23_MOTION_OVERLAP = 25;
const LTX23_CAPTURE_TAIL = 49;

export function ltx23GenerationMode(mode) {
  return ["text_to_video", "image_to_video", "first_last_frame"].includes(mode);
}

export function ltxFrameCount(duration, fps) {
  const raw = Math.max(9, Math.round(Number(duration) * Number(fps)));
  // Nearest native length, with ties going to the shorter window.
  return 1 + 8 * Math.floor((raw + 2) / 8);
}

export function ltxCarryLengths(max) {
  return Array.from({ length: Math.max(0, Math.floor((Math.min(max, LTX23_MAX_FRAMES) - 1) / 8) + 1) },
    (_, index) => 1 + 8 * index);
}

export function ltxSavedContinuity(asset) {
  const state = asset?.ltxContinuity;
  return state?.version === 1 && Number.isInteger(state.tailFrames) && state.tailFrames >= 1 ? state : null;
}

export function ltxLinkedTier(asset) {
  const settings = asset?.recipe?.rawAdapterSettings ?? asset?.generationSet?.recipe?.rawAdapterSettings;
  return settings?.ltx23Tier ?? quantizeTier(settings?.mlxQuantize);
}

export function ltxInitialCapture(frames) {
  return { captureHeadFrames: ltxCarryLengths(Math.min(25, frames)).at(-1) };
}

export function ltxInitialLinkedSettings(state, frames) {
  return {
    ...ltxInitialCapture(frames),
    overlapFrames: ltxCarryLengths(Math.min(LTX23_MOTION_OVERLAP, state.tailFrames, state.windowFrames - 1, frames - 1)).at(-1),
    ...(state.hasAudio === false ? { audioHoldFrames: 0 } : {}),
  };
}

export function ltxContinuitySummary(settings, frames, audible) {
  const overlap = settings.overlapFrames ?? LTX23_MOTION_OVERLAP;
  const regenerate = settings.regenerateFrames ?? 0;
  const retained = overlap - regenerate;
  return {
    overlap,
    regenerate,
    retained,
    netAdded: frames - overlap,
    audioHold: settings.audioHoldFrames ?? (audible ? retained : 0),
    captureTail: settings.captureTailFrames ?? Math.min(LTX23_CAPTURE_TAIL, frames),
  };
}

function ltxAudioLatentBoundary(frame, fps) {
  const scaled = frame * 25;
  const lower = Math.floor(scaled / fps);
  const remainder = scaled % fps;
  return lower + Number(remainder * 2 > fps || (remainder * 2 === fps && lower % 2 === 1));
}

// Both continuous backends and Candle continuity require the original decoded count on the grid.
export function ltxDecodedGuideError(guides, frameLimit, { continuous }) {
  const maxLegalFrames = frameLimit - (frameLimit - 1) % 8;
  const workflow = continuous ? "continuous video" : "LTX-2.3 continuity on Candle";
  const increase = continuous ? "increase the window length or total duration" : "increase the clip duration";
  for (const asset of guides) {
    const frames = asset?.file?.frameCount;
    if (!Number.isInteger(frames) || frames <= 0) continue;
    const name = asset.displayName ?? asset.name ?? "A decoded guide";
    if (frames > frameLimit) {
      return `${name} has ${frames} frames. Trim it to ${maxLegalFrames} frames, choose a shorter guide, or ${increase}.`;
    }
    if (frames % 8 !== 1) {
      const shorter = frames - (frames - 1) % 8;
      const alternative = shorter + 8 <= frameLimit ? `a guide with ${shorter + 8} frames` : "another guide on the same frame grid";
      return `${name} has ${frames} frames. Trim it to ${shorter} frames or choose ${alternative} for ${workflow}.`;
    }
  }
  return null;
}

export function ltxContinuityError({
  source, linked, settings, frames, fps, noAudio, compatibleAssets, videoAssets, hasFirstFrame, hasLastFrame,
}) {
  const saved = ltxSavedContinuity(source);
  const canHoldAudio = saved?.hasAudio === true && !noAudio;
  const summary = ltxContinuitySummary(settings, frames, canHoldAudio);
  const { overlap, regenerate, retained, audioHold, captureTail } = summary;
  const { captureHeadFrames, scene, endAnchor, replacesAssetId } = settings;
  const onGrid = (value) => Number.isInteger(value) && value >= 1 && value % 8 === 1;
  const findState = (id) => ltxSavedContinuity(compatibleAssets.find((asset) => asset.id === id));

  if (!LTX23_CONTINUITY_FPS.includes(fps) || !onGrid(frames) || frames > LTX23_MAX_FRAMES) {
    return "Choose a supported LTX-2.3 render length and frame rate.";
  }
  if (!onGrid(captureTail) || captureTail > frames || (captureHeadFrames != null &&
      (!onGrid(captureHeadFrames) || captureHeadFrames > frames))) {
    return "Choose saved motion and opening lengths that fit this render.";
  }
  if (linked) {
    if (!saved || !findState(source.id)) {
      return "Choose a take with matching LTX-2.3 continuity, or turn off linked continuation to use ordinary Extend.";
    }
    if (!onGrid(overlap) || overlap >= Math.min(frames, saved.windowFrames) || overlap > saved.tailFrames) {
      return `This source saved ${saved.tailFrames} motion frames. Choose an overlap that fits both takes.`;
    }
    if (!Number.isInteger(regenerate) || regenerate < 0 || regenerate % 8 !== 0 || regenerate >= overlap) {
      return "Choose a redraw range that leaves some of the overlap held.";
    }
    if (!Number.isInteger(audioHold) || audioHold < 0 || audioHold > overlap || (audioHold > 0 && !canHoldAudio)) {
      return "Audio hold must fit within the overlap. Choose zero when the source or render is silent.";
    }
  }
  const start = linked ? (saved.startFrame ?? 0) + saved.windowFrames - overlap : 0;
  const audioLatent = (frame) => ltxAudioLatentBoundary(start + frame, fps);
  if (linked && audioHold > 0 && audioLatent(audioHold) === audioLatent(0)) {
    return "This frame range contains no saved audio latent. Increase audio hold or set it to zero.";
  }
  const strength = scene?.strength ?? 0;
  if (!Number.isFinite(strength) || strength < 0 || strength > 1 ||
      (scene?.source === "reset" && strength !== 0) ||
      (strength > 0 && !linked && scene?.source !== "replace")) {
    return "Choose a saved scene for a strength from 0 to 1.";
  }
  if (scene?.source === "replace" && !findState(scene.assetId)) {
    return "Choose a saved scene take with the same model, tier, resolution and frame rate.";
  }
  if (!linked && hasFirstFrame && strength > 0) {
    return "The starting image and the scene reference use the same opening row. Set scene strength to zero or remove the starting image.";
  }
  if (endAnchor) {
    if (hasLastFrame) return "Choose either a last image or an end anchor for this take.";
    const end = findState(endAnchor.assetId);
    const endRow = (frames - endAnchor.frames) / 8;
    const heldRows = linked ? (retained - 1) / 8 + 1 : 0;
    const sceneRow = linked && strength > 0 ? (overlap - 1) / 8 + 1 : 0;
    if (!end || !onGrid(endAnchor.frames) || endAnchor.frames > (end.headFrames ?? 0) ||
        endRow <= heldRows || endRow <= sceneRow) {
      return "Choose a compatible end anchor and leave at least one unheld video row between the holds.";
    }
    const endAudio = endAnchor.audioHoldFrames ?? 0;
    const endStart = frames - endAnchor.frames;
    if (!Number.isInteger(endAudio) || endAudio < 0 || endAudio > endAnchor.frames ||
        (endAudio > 0 && (noAudio || !end.hasAudio || audioLatent(endStart) < audioLatent(linked ? audioHold : 0) ||
          audioLatent(endStart + endAudio) === audioLatent(endStart)))) {
      return "Choose an end audio hold within the anchor and outside the opening hold, or set it to zero.";
    }
  }
  if (replacesAssetId) {
    const replaced = ltxSavedContinuity(videoAssets.find((asset) => asset.id === replacesAssetId && !asset.status?.trashed));
    if (!replaced || (replaced.parentAssetId ?? null) !== (source?.id ?? null)) {
      return "This replacement needs the original parent. Restore it or clear replacement.";
    }
  }
  return null;
}
