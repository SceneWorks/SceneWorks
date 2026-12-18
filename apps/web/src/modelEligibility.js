// Shared per-screen model-eligibility predicates (sc-5946). Each Studio already
// derived "can this model serve this screen?" inline; those predicates are lifted here
// verbatim so the per-Studio availability gates and the screens themselves agree on
// exactly which models qualify. Predicates are capability + Mac-gating only (no install
// state) — callers layer installState via the helpers at the bottom.
import { POSE_DETECT_MODEL_ID, VISION_CAPTION_MODEL_ID } from "./constants.js";

// The 4-step Lightning toggle is the typed `video.supportsLightning` product fact of the two
// shipped Wan A14B engines, served on every platform. Never infer it from `downloads`: the API
// keeps only the host OS's rows, and the Lightning pair is a macOS-only row that the Candle worker
// fetches on first use. Imported same-family checkpoints do not inherit the builtin Lightning route.
export function wanLightningAvailable(model) {
  return model?.type === "video" && !model?.importedSource && model?.video?.supportsLightning === true;
}

// Paired high/low-noise LoRA uploads belong to the two shipped 14B generation backbones.
// VACE Fun also has sizeClass 14b, but only advertises replace_person.
export function wanPairedLoraAvailable(model) {
  return model?.family === "wan-video" && model?.type === "video" && !model?.importedSource &&
    model?.loraCompatibility?.sizeClass === "14b" &&
    model?.capabilities?.some((mode) => mode === "text_to_video" || mode === "image_to_video") === true;
}

export function ltxIcLoraRequired(model, mode) {
  return model?.family === "ltx-video" && model?.type === "video" &&
    ["2.3", "2.5"].includes(model?.loraCompatibility?.generation) &&
    !model?.importedSource &&
    ["extend_clip", "video_bridge", "replace_person"].includes(mode);
}

// Candle's native video tier picker needs a shipped Windows/Linux variant ladder. LTX 2.3
// still uses its separate legacy quantization control; LTX 2.5 has the native tier ladder.
export function candleVideoTierPickerAvailable(model) {
  return model?.type === "video" && !model?.importedSource &&
    !(model?.family === "ltx-video" && model?.loraCompatibility?.generation === "2.3") &&
    model?.downloads?.some((download) => download.variant &&
      download.platforms?.some((platform) => platform === "windows" || platform === "linux")) === true;
}

// Hires.fix needs a second diffusion pass. The catalog states, as an author-owned typed fact,
// which image engines cannot run it (the shipped low-step SDXL Lightning checkpoint); absent or
// true means supported. Never infer this from mutable defaults such as `defaults.steps`.
export function hiresFixUnsupported(model) {
  return model?.image?.supportsHiresFix === false;
}

// The FLUX.3 image family: layout boxes, ordered references, reference-canvas geometry,
// the nvfp4 tier and prompt enhancement all key off this one family/type fact.
export function isFlux3ImageModel(model) {
  return model?.family === "flux3" && model?.type === "image";
}

// Platform support is supplied by the catalog projection of typed routes and feature facts.
// Readiness switches keep all gates inert until capabilities arrive.
const MLX_NOT_AVAILABLE_LABEL = "Not available on Mac (MLX only)";
const CANDLE_NOT_AVAILABLE_LABEL = "Not available on this platform (macOS/MLX only)";

// The inert default used until the capabilities endpoint responds (and the permanent value on
// observe-mode deployments). Every helper below short-circuits to "not blocked".
export const DEFAULT_CAPABILITIES = {
  macGatingActive: false,
  candleGatingActive: false,
  platform: "",
  notAvailableLabel: MLX_NOT_AVAILABLE_LABEL,
  features: {},
  training: { supportedKernels: [], lokrOnWanSupported: false },
};

// Runtime shape check for the capabilities endpoint payload.
export function isValidCapabilitiesPayload(value) {
  return Boolean(
    value &&
    typeof value === "object" &&
    !Array.isArray(value) &&
    (typeof value.macGatingActive === "boolean" || typeof value.candleGatingActive === "boolean"),
  );
}

// Active served backend when platform gating is engaged ("mlx" | "candle"), or null pre-load / in
// observe mode where every gating helper stays inert.
export function activeGatingBackend(caps) {
  if (caps?.macGatingActive) return "mlx";
  if (caps?.candleGatingActive) return "candle";
  return null;
}

// Backend key for served per-backend tables (memoryGuidance, decoders, sampler limits).
export function servedBackend(caps) {
  return activeGatingBackend(caps) === "mlx" ? "mlx" : "candle";
}

// Whether platform gating is engaged at all (inert pre-load and in observe mode).
export function gatingActive(caps) {
  return activeGatingBackend(caps) !== null;
}

function notAvailableLabelFor(caps, backend) {
  if (backend === "candle") return CANDLE_NOT_AVAILABLE_LABEL;
  return caps?.notAvailableLabel || MLX_NOT_AVAILABLE_LABEL;
}

function modelSupportFor(model, backend) {
  if (backend === "mlx") return model?.macSupport ?? null;
  if (backend === "candle") return model?.candleSupport ?? null;
  return null;
}

// Compose the user-facing affordance text from a backend UnsupportedReason
// ({ feature, detail, suggestedEpic }).
export function reasonText(caps, reason) {
  const backend = activeGatingBackend(caps);
  const base = notAvailableLabelFor(caps, backend);
  if (!reason) return base;
  const detail = reason.detail || reason.feature || "";
  const epic = backend !== "candle" && reason.suggestedEpic ? ` (${reason.suggestedEpic})` : "";
  return detail ? `${base} — ${detail}${epic}` : base;
}

function featureLabel(feature) {
  switch (feature) {
    case "pose":
      return "pose conditioning";
    case "reference":
      return "reference / identity conditioning";
    case "edit":
      return "image editing";
    case "lycoris":
      return "third-party LyCORIS LoRA";
    default:
      return feature;
  }
}

// A whole model with no lane on the active backend → hidden/disabled in pickers.
// Returns `{ blocked, backend, reason, text }` or `null`.
export function modelBlock(model, caps) {
  const backend = activeGatingBackend(caps);
  if (!backend) return null;
  const support = modelSupportFor(model, backend);
  if (support?.supported === false) {
    const reason = support.reason ?? null;
    return { blocked: true, backend, reason, text: reasonText(caps, reason) };
  }
  return null;
}

// A per-model feature control (pose / reference / edit / lycoris) the model can't run on the
// active backend. Returns `{ blocked, backend, text }` or `null`.
export function modelFeatureBlock(model, caps, feature) {
  const backend = activeGatingBackend(caps);
  if (!backend) return null;
  const features = modelSupportFor(model, backend)?.features;
  if (features && features[feature] === false) {
    const base = notAvailableLabelFor(caps, backend);
    const text =
      backend === "candle"
        ? `${base} — this model's ${featureLabel(feature)} is not available on this platform.`
        : `${base} — this model's ${featureLabel(feature)} is not available in the native flow on Mac.`;
    return { blocked: true, backend, text };
  }
  return null;
}

// Whether a `video_generate` mode is unavailable on the active backend for the given video model.
// Returns `{ blocked, backend, text }` or `null`.
export function videoModeBlock(model, caps, mode) {
  const backend = activeGatingBackend(caps);
  if (!backend) return null;
  const modes = modelSupportFor(model, backend)?.features?.videoModes;
  if (modes && modes[mode] === false) {
    const base = notAvailableLabelFor(caps, backend);
    const text =
      backend === "candle"
        ? `${base} — this model only supports this mode on macOS.`
        : `${base} — the selected model doesn't support this mode on macOS.`;
    return { blocked: true, backend, text };
  }
  return null;
}

// A non-model surface (imageUpscale, poseFromPhoto, personDetect, datasetCaptioning, videoUpscale).
// Returns `{ blocked, backend, reason, text }` or `null`. Video modes are gated per-model via
// videoModeBlock, not here (sc-3773).
export function featureBlock(caps, key) {
  const backend = activeGatingBackend(caps);
  if (!backend) return null;
  const feature = caps?.features?.[key];
  if (feature && feature.supported === false) {
    const reason = feature.reason ?? null;
    return { blocked: true, backend, reason, text: reasonText(caps, reason) };
  }
  return null;
}

// Whether a specific image_upscale engine should be hidden from the picker on this platform.
// Gated directly off the platform-intrinsic capability export flags so the check is
// gating-independent (hidden pre-load until capabilities confirm support).
export function upscaleEngineBlocked(caps, engine) {
  if (engine === "seedvr2") {
    return caps?.features?.imageUpscaleSeedvr2?.supported !== true;
  }
  // Iris restoration (sc-25683): platform-intrinsic like SeedVR2 (native MLX on Mac, Candle on
  // Windows/Linux). Whether the task is INSTALLED is a separate gate (upscaleEngines.js).
  if (engine === "iris") {
    return caps?.features?.imageUpscaleIris?.supported !== true;
  }
  // Kandinsky ImageSR 2.0 (SW-7281): platform-intrinsic like SeedVR2/Iris (MLX on Mac, Candle on
  // Windows/Linux); installation is gated separately via `kandinsky_imagesr_2.installState`.
  if (engine === "kandinsky-imagesr") {
    return caps?.features?.imageUpscaleKandinskyImagesr?.supported !== true;
  }
  return false;
}

// Whether a training kernel has no native trainer on the active backend (so its base model is gated
// in Training). Keyed on the server's served supported-kernel sets; inert pre-load / observe mode.
export function trainingKernelBlocked(caps, kernel) {
  const backend = activeGatingBackend(caps);
  if (!backend || !kernel) return false;
  if (backend === "mlx") {
    const supported = caps?.training?.supportedKernels ?? [];
    return !supported.includes(kernel);
  }
  const supported = caps?.training?.candleSupportedKernels;
  return Array.isArray(supported) && !supported.includes(kernel);
}

// Whether Kronecker (LoKr) network type is blocked for Wan targets on the active backend.
export function lokrOnWanBlocked(caps, kernel) {
  return (
    activeGatingBackend(caps) === "mlx" &&
    (kernel ?? "").startsWith("wan") &&
    caps?.training?.lokrOnWanSupported === false
  );
}

// Partition a model list into the active-backend-available ones (for the picker) — a no-op when
// gating is inactive.
export function availableModels(models, caps) {
  if (!gatingActive(caps)) return models ?? [];
  return (models ?? []).filter((model) => !modelBlock(model, caps));
}

// The models hidden from a picker on the active backend, so a screen can show an unavailable notice.
export function blockedModels(models, caps) {
  if (!gatingActive(caps)) return [];
  return (models ?? []).filter((model) => Boolean(modelBlock(model, caps)));
}

// Image generation modes a model can serve (ImageStudio mode tabs).
export const IMAGE_MODES = ["text_to_image", "edit_image", "character_image"];

// Video generation modes a model can advertise (VideoStudio modeOptions).
export const VIDEO_MODES = [
  "text_to_video",
  "image_to_video",
  "first_last_frame",
  "extend_clip",
  "video_bridge",
  "replace_person",
  "reference_to_video",
  "animate_character",
];

// Audio generation modes the Audio Studio exposes (epic 13400 C0/C1 mirror these keys).
export const AUDIO_MODES = ["speech", "music", "sfx", "voiceclone"];

// Vector Studio modes. A manifest must declare the mode and the selected native backend provider;
// install state is evaluated separately so a missing-but-eligible model can be offered for download.
export const VECTOR_MODES = ["image_to_svg", "text_to_svg"];

export function vectorModelServesMode(model, mode, caps) {
  if (model?.type !== "vector" || !VECTOR_MODES.includes(mode) || !model?.capabilities?.includes(mode)) {
    return false;
  }
  const backend = caps?.platform === "macos" || caps?.platform === "darwin" ? "mlx" : "candle";
  return model?.vector?.providers?.[backend]?.available === true;
}

export function vectorModelAvailability(model, mode, caps) {
  if (model?.type !== "vector" || !VECTOR_MODES.includes(mode) || !model?.capabilities?.includes(mode)) {
    return { available: false, reason: "unsupported_mode" };
  }
  const backend = caps?.platform === "macos" || caps?.platform === "darwin" ? "mlx" : "candle";
  const provider = model?.vector?.providers?.[backend];
  if (provider?.available !== true) {
    return { available: false, reason: provider?.reason ?? "provider_not_linked", backend };
  }
  if (model?.installState !== "installed" || model?.cacheState !== "complete") {
    return {
      available: false,
      reason: model?.cacheState === "incomplete" ? "model_incomplete" : "model_missing",
      backend,
    };
  }
  return { available: true, reason: null, backend, providerId: provider.id };
}

export function vectorModelUsable(model, caps) {
  return model?.type === "vector" && VECTOR_MODES.some((mode) => vectorModelServesMode(model, mode, caps));
}

// Conditioning kinds that mark a voice-clone (voice-conversion / speaker-embedding) model —
// distinct from ACE-Step's "AudioEdit" conditioning, which is a music-editing signal, not a
// reference/identity signal. Compared case-insensitively so manifest casing never matters.
const VOICE_CLONE_CONDITIONING = new Set(["referenceaudio", "voiceembedding"]);

// Image Studio — single authority for "does this model serve this image mode?". A model serves a
// mode when it declares the capability and, under active platform gating, the served backend
// supports that feature for it.
export function imageModelServesMode(model, mode, caps) {
  // sc-13634 (#1780) taught ImageStudio's local copy that an ABSENT capability array is a
  // legacy installed-model record which historically meant "Text". This mirror kept the old
  // `?? []` reading, so the two authorities disagreed for exactly those records: the studio
  // offered them in Text while anything reading this predicate (the screen gate, download
  // offers, and the Simple Image Studio) treated them as serving nothing. An EXPLICIT list —
  // including `[]` — stays authoritative in both, so an edit-only or reference-only model
  // still can never leak into Text.
  const capabilitiesDeclared = Array.isArray(model?.capabilities);
  const capabilities = capabilitiesDeclared ? model.capabilities : [];
  if (!IMAGE_MODES.includes(mode)) return false;
  if (mode === "edit_image") {
    return (
      (capabilities.includes("edit_image") || capabilities.includes("image_edit")) &&
      !modelFeatureBlock(model, caps, "edit")
    );
  }
  if (mode === "character_image") {
    return capabilities.includes("character_image") && !modelFeatureBlock(model, caps, "reference");
  }
  return !capabilitiesDeclared || capabilities.includes("text_to_image");
}

// Usable on Image Studio: an image-type model that isn't platform-blocked and serves ≥1 mode.
export function imageModelUsable(model, caps) {
  return (
    model?.type === "image" &&
    !modelBlock(model, caps) &&
    IMAGE_MODES.some((mode) => imageModelServesMode(model, mode, caps))
  );
}

// Video Studio — the ONE authority for "does this model serve this mode?" (VideoStudio.jsx imports
// it rather than keeping a local copy).
//
// Two conjuncts:
//   * the model DECLARES the mode (the manifest capability), and
//   * under active platform gating, the active backend claims it for this model (`videoModeBlock`).
//
// Pre-load (before `GET /api/v1/capabilities/mac` responds, when `DEFAULT_CAPABILITIES` keeps
// gating inert) and on a Mac in observe mode, `videoModeBlock` returns `null` so this function
// collapses back to `capabilities.includes(mode)`.
export function videoModelServesMode(model, mode, caps) {
  return (
    Boolean(model?.capabilities?.includes(mode)) &&
    !videoModeBlock(model, caps, mode)
  );
}

// Usable on Video Studio: a video-type model that isn't platform-blocked and serves ≥1 mode.
export function videoModelUsable(model, caps) {
  const platform = caps?.platform ?? "";
  return (
    model?.type === "video" &&
    !modelBlock(model, caps) &&
    !(model?.macOnly === true && platform !== "macos") &&
    VIDEO_MODES.some((mode) => videoModelServesMode(model, mode, caps))
  );
}

// Audio Studio — capability-driven per-mode eligibility, derived from the model's `audio`
// sub-block (mirrors how videoModelServesMode reads video capabilities; no hardcoded ids).
// Each seeded model maps to exactly one mode and fails the other three:
//   * speech     — a text-to-speech model: it ships a voice bank (audio.voices[] non-empty →
//                  Kokoro-82M), OR advertises streaming (audio.supportsStreaming → MOSS-TTS-Realtime,
//                  sc-13675), OR advertises multi-speaker dialogue (audio.supportsMultiSpeaker →
//                  MOSS-TTSD, sc-13676). A streaming / multi-speaker TTS has no fixed voice list (it
//                  speaks in its own voice(s)), so that capability is its speech signal — never a
//                  hardcoded id.
//   * music      — advertises audio-editing ops (audio.editModes[]: inpaint/repaint/extend) → ACE-Step,
//                  OR sings segmented lyrics (audio.supportsSegmentedLyrics → the six YuE lyrics2song
//                  checkpoints, sc-19383). A lyrics-to-song model has no edit surface, so the lyrics
//                  capability is its music signal; without it YuE CoT would fall through to sfx.
//   * voiceclone — conditions on a reference / speaker-identity embedding
//                  (audio.conditioning ⊇ ReferenceAudio | VoiceEmbedding). → OpenVoice V2, Chatterbox-VE.
//                  ACE-Step's conditioning is "AudioEdit" (a music-edit signal), so it does NOT match.
//                  YuE ICL's ReferenceAudio is a SONG prompt (a lyrics2song model), not a voice to clone,
//                  so a model that sings segmented lyrics never serves voiceclone.
//   * sfx        — a general text-to-audio generator (audio.sampleRates[]) that is none of the above. → MOSS.
// A model that plans a SYMBOLIC SONG (audio.supportsSymbolicSong → YuE2, sc-22998) serves none of
// the four: its request is a style + lyrics + score plan with a decoder choice, which none of these
// modes builds, and it would otherwise fall through to sfx on its sample rate alone. It is surfaced
// by its own experimental surface (sc-23000), never through an existing mode.
function audioBlock(model) {
  return model?.audio && typeof model.audio === "object" ? model.audio : null;
}

function audioHasVoices(audio) {
  return Array.isArray(audio?.voices) && audio.voices.length > 0;
}

// A streaming TTS (backend Capabilities.supports_streaming, sc-13675). Its own speech signal: a
// streaming text-to-speech model has no fixed voice bank, so it serves Speech on this flag instead.
function audioSupportsStreaming(audio) {
  return audio?.supportsStreaming === true;
}

// A multi-speaker / long-form dialogue TTS (backend Capabilities.supports_multi_speaker, sc-13676).
// Like a streaming TTS it has no fixed voice bank (it maps opaque [S1]/[S2] turn labels to its own
// voices), so the multi-speaker flag is its speech signal and reveals the segmented-script editor.
function audioSupportsMultiSpeaker(audio) {
  return audio?.supportsMultiSpeaker === true;
}

function audioHasEditModes(audio) {
  return Array.isArray(audio?.editModes) && audio.editModes.length > 0;
}

// A lyrics-to-song model (backend Capabilities.supports_segmented_lyrics — YuE, sc-19383).
function audioSingsSegmentedLyrics(audio) {
  return audio?.supportsSegmentedLyrics === true;
}

function audioGenerates(audio) {
  // A generative (text→waveform) model advertises the sample rates it emits.
  return Array.isArray(audio?.sampleRates) && audio.sampleRates.length > 0;
}

function audioHasVoiceCloneConditioning(audio) {
  const conditioning = Array.isArray(audio?.conditioning) ? audio.conditioning : [];
  return conditioning.some((kind) => VOICE_CLONE_CONDITIONING.has(String(kind).toLowerCase()));
}

function audioPlansSymbolicSong(audio) {
  return audio?.supportsSymbolicSong === true;
}

export function audioModelServesMode(model, mode) {
  const audio = audioBlock(model);
  if (!audio || audioPlansSymbolicSong(audio)) {
    return false;
  }
  if (mode === "speech") {
    return audioHasVoices(audio) || audioSupportsStreaming(audio) || audioSupportsMultiSpeaker(audio);
  }
  if (mode === "music") {
    return audioHasEditModes(audio) || audioSingsSegmentedLyrics(audio);
  }
  if (mode === "voiceclone") {
    return audioHasVoiceCloneConditioning(audio) && !audioSingsSegmentedLyrics(audio);
  }
  if (mode === "sfx") {
    return (
      audioGenerates(audio) &&
      !audioHasVoices(audio) &&
      !audioSupportsStreaming(audio) &&
      !audioSupportsMultiSpeaker(audio) &&
      !audioHasEditModes(audio) &&
      !audioSingsSegmentedLyrics(audio) &&
      !audioHasVoiceCloneConditioning(audio)
    );
  }
  return false;
}

// Usable on Audio Studio: an audio-type model that isn't platform-blocked and serves ≥1 mode.
export function audioModelUsable(model, caps) {
  return (
    model?.type === "audio" &&
    !modelBlock(model, caps) &&
    AUDIO_MODES.some((mode) => audioModelServesMode(model, mode))
  );
}

// Document Studio's default interleave model (SW-F408). SenseNova-U1 8B Infographic V3 is the only
// SenseNova-U1 base left in the catalog with the `interleave` capability; this mirrors the Rust
// `sceneworks_options::sensenova_validation::DEFAULT_SENSENOVA_MODEL_ID` the API applies when a
// request names no model.
export const DEFAULT_DOCUMENT_MODEL_ID = "sensenova_u1_8b_infographic_v3";

// The interleave model Document Studio should use: the requested (saved/picked) id while it is still
// offered, else the default V3, else the first offered model. A saved draft naming a retired or
// uninstalled model therefore lands on V3 rather than an arbitrary list order. `""` when none is
// offered.
export function pickDocumentModelId(interleaveModels, requested) {
  const ids = (interleaveModels ?? []).map((model) => model?.id).filter(Boolean);
  if (requested && ids.includes(requested)) {
    return requested;
  }
  if (ids.includes(DEFAULT_DOCUMENT_MODEL_ID)) {
    return DEFAULT_DOCUMENT_MODEL_ID;
  }
  return ids[0] ?? "";
}

// Document Studio download offers with the default model first, so an empty install is offered V3
// before anything else.
export function documentDownloadOffers(models, caps) {
  const offers = downloadOffersFor(models, documentModelUsable, caps);
  return [
    ...offers.filter((model) => model?.id === DEFAULT_DOCUMENT_MODEL_ID),
    ...offers.filter((model) => model?.id !== DEFAULT_DOCUMENT_MODEL_ID),
  ];
}

// Document Studio — mirrors DocumentStudio.jsx `modelSupportsInterleave` (SenseNova-U1).
export function documentModelUsable(model, caps) {
  return (
    model?.type === "image" &&
    !modelBlock(model, caps) &&
    Array.isArray(model?.capabilities) &&
    model.capabilities.includes("interleave")
  );
}

// Reference-image → JSON caption (epic 8102, sc-8110). The vision captioner is a single,
// catalog-pinned utility model (`vision_caption_qwen3vl_8b`), so usability is "this IS the
// captioner model AND it can run here", not a capability sweep.
export function visionCaptionModelUsable(model, caps) {
  if (model?.id !== VISION_CAPTION_MODEL_ID) {
    return false;
  }
  if (modelBlock(model, caps)) {
    return false;
  }
  if (model?.macOnly === true) {
    const platform = caps?.platform ?? "";
    if (platform && platform !== "macos") {
      return false;
    }
  }
  return true;
}

// Photo → skeleton pose detection (Pose Library "Create" tab). Like the vision captioner this is
// a single catalog-pinned UTILITY model rather than a family, so usability is "this IS the detector
// AND it can run here", not a capability sweep — `dwpose_pose_detector` declares `capabilities: []`,
// so any capability-shaped predicate would match nothing.
//
// No `platforms` / `macOnly` branch, unlike visionCaptionModelUsable: the entry is deliberately
// unscoped because the `ort` lane runs everywhere (CoreML on macOS, CUDA/CPU off-Mac). Whether the
// SURFACE is available under active gating is answered by `featureBlock(caps, "poseFromPhoto")`.
export function poseDetectModelUsable(model, caps) {
  return model?.id === POSE_DETECT_MODEL_ID && !modelBlock(model, caps);
}

// Character Studio — mirrors CharacterStudio.jsx angle/pose predicates.
export function angleModelUsable(model, caps) {
  return !modelBlock(model, caps) && Array.isArray(model?.ui?.viewAngles) && model.ui.viewAngles.length > 0;
}

export function poseModelUsable(model, caps) {
  return (
    !modelBlock(model, caps) &&
    !modelFeatureBlock(model, caps, "pose") &&
    Boolean(model?.ui?.poseLibrary)
  );
}

// Strict-control modes the selected backbone advertises (sc-8245). The single source of truth is the
// model's `ui.controlModes` — supplied by the live catalog from the manifest (the worker's
// STRICT_CONTROL_ENGINES `supported_kinds`). Canonical-ordered (pose, canny, depth) and de-duplicated so
// the picker renders deterministically regardless of manifest ordering; unknown modes are dropped (the
// worker only admits pose/canny/depth). Empty array ⇒ the backbone supports no strict control and the
// panel hides. Pure (model in → modes out), so the picker and its gate share exactly one notion of
// "supported_kinds".
export const CONTROL_MODE_ORDER = ["pose", "canny", "depth"];

export function supportedControlModes(model) {
  const declared = Array.isArray(model?.ui?.controlModes) ? model.ui.controlModes : [];
  const present = new Set(
    declared
      .filter((mode) => typeof mode === "string")
      .map((mode) => mode.trim().toLowerCase()),
  );
  return CONTROL_MODE_ORDER.filter((mode) => present.has(mode));
}

export function controlOverlayBaseModelFor(model) {
  return model?.ui?.controlOverlay
    ? model.ui.controlOverlayBaseModel || model.id
    : null;
}

// Character Studio needs Angles OR Poses support.
export function characterModelUsable(model, caps) {
  return angleModelUsable(model, caps) || poseModelUsable(model, caps);
}

export function modelInstallComplete(model) {
  return model?.installState !== "missing" && model?.installState !== "incomplete";
}

export function generationModelsForType(models, type) {
  return (models ?? []).filter(
    (model) => model?.type === type && modelInstallComplete(model) && model?.usable !== false,
  );
}

// Does the user have ≥1 complete model usable on this screen?
// Matches what the Studios' pickers actually offer (they source from models with
// installState !== "missing"), so a screen is never gated while its picker still shows a
// model. Missing and torn/incomplete installs gate the screen; usable stale installs are reported
// as installed with updateAvailable and therefore stay available.
export function hasUsableModelFor(models, predicate, caps) {
  // `usable !== false` keeps the screen-gate in lockstep with the pickers, which
  // exclude not-yet-runnable external base models (sc-10667).
  return (models ?? []).some(
    (model) =>
      modelInstallComplete(model) &&
      model?.usable !== false &&
      predicate(model, caps),
  );
}

// The catalog entries among `ids` that a feature needs but doesn't have (epic 17625 made the
// utility resolvers — DWPose, the person detector — cache-only, so "not installed" is a job-time
// error, never a mid-job download). Returns them in the order `ids` was given, so the caller's
// declaration order is the display order.
//
// An id with NO catalog entry is treated as SATISFIED and omitted, matching the Pose Library gate:
// `models` is empty on first render, and an API too old to declare a utility entry still has a
// worker that resolves it, so "not found" must never read as "missing" — that would block a working
// install. Only an entry that positively reports missing/incomplete counts.
export function missingRequiredModels(models, ids) {
  const catalog = models ?? [];
  return (ids ?? [])
    .map((id) => catalog.find((model) => model?.id === id))
    .filter((model) => model && !modelInstallComplete(model));
}

// The models to OFFER for download when a screen is gated: catalog models usable on the
// screen that aren't installed, recommended-first. Falls back to any eligible-but-not-
// installed model so every screen has at least the models that would unlock it.
export function downloadOffersFor(models, predicate, caps) {
  const eligible = (models ?? []).filter(
    (model) =>
      model?.installState !== "installed" &&
      model?.usable !== false &&
      model?.downloadable !== false &&
      predicate(model, caps),
  );
  const recommended = eligible.filter((model) => model?.recommended === true);
  return recommended.length ? recommended : eligible;
}
