// Which models each studio shows a control for (SW-7495), for the model settings reference.
//
// A studio panel draws a generated control either through GeneratedOptionPanel, which tests the
// option's `appliesWhen` unless the item says `skipPredicate: true`, or directly through
// GeneratedOptionControl / a hand-built field, which never tests it. In both bypass cases the
// studio decides visibility itself, from `visible:` flags and the JSX around the control. The
// generator therefore takes a control's model list from these gates, not from `appliesWhen`, for
// every control a panel draws without the predicate; modelSettingsReference.js refuses a bypassed
// control that has no gate here.
//
// Each gate reads the same model facts the studio reads, through the studio's own helpers where
// the studio has one (`promptEnhancementAvailable`, `lossyAttentionAvailable`, `isLtx25VideoModel`,
// ...). A gate is `(model, env) => boolean`; the generator asks it for every `env` of the studio
// (backend, mode tab) and lists the model when any answer is true. Gates leave out machine state
// (installed checkpoints, picked values, attached files): they answer "can this model show the
// control", not "is it showing now". `available(model, env)` is the studio's own model filter for
// an env (a mode tab lists only the models that serve it); a gate marked `standalone` skips it.
//
// A few controls depend on facts the catalog fixture does not carry, because the API adds them
// per machine (installed text encoders, for example). Their gate is `onThisMachine(text)`: the
// reference prints `text` as the model list instead of computing one.

import { AUDIO_MODES, VIDEO_MODES, angleModelUsable, audioModelServesMode, candleVideoTierPickerAvailable, hiresFixUnsupported, isFlux3ImageModel, poseModelUsable, supportedControlModes, videoModelServesMode, wanLightningAvailable } from "../modelEligibility.js";
import { promptEnhancementAvailable } from "../promptEnhancement.js";
import { fixedStepsForModel, guidanceMethodOptionsFromModel } from "../samplerOptions.js";
import { lossyAttentionAvailable } from "../lossyAttention.js";
import { mossAccelerationAvailable, isMossEdit } from "../mossImage.js";
import { pidToggleEligible } from "../pidEligibility.js";
import { showTransparencyToggle } from "../qwenAlpha.js";
import { sourcePrecisionLabel } from "../quantTier.js";
import { nagCapabilityForModel, supportsH3ImageSampler } from "../screens/imageStudio/samplingControls.js";
import { isLtx23PipelineModel, isLtx25VideoModel } from "../screens/videoStudio/videoTierHelpers.js";
import { isMinimaxH3CatalogModel } from "../minimaxH3Composition.js";
import { modelIsMinimaxH3 } from "../minimaxH3Turbo.js";
import { replacementModeApplies } from "../videoStudioValidation.js";
import { DURATION_MODES, SAMPLING_KNOB_MODES, isVoiceCloneConverter } from "../screens/audioStudio/audioStudioHelpers.js";
import { isIclSongModel, isSegmentedSongModel } from "../yueSongModels.js";

import { everyModel } from "./controlGateHelpers.js";

function standalone(gate) {
  return Object.assign((...args) => gate(...args), { standalone: true });
}

function onThisMachine(text) {
  return Object.assign(() => false, { modelsText: text });
}

// The quality tiers a model can be picked at: the distinct `variant`s of its downloads, which the
// API projects into the `variants` list the tier picker reads (`allPossibleTiers`).
const downloadTiers = (model) => new Set((model.downloads ?? []).map((download) => download.variant).filter(Boolean)).size;

const TEXT_ENCODER_TEXT =
  "depends on this machine: the field appears when SceneWorks finds an installed text encoder that fits the selected model.";

const BACKENDS = ["mlx", "candle"];
const cross = (backends, modes) => backends.flatMap((backend) => modes.map((mode) => ({ backend, mode })));

// ---- Image Studio ------------------------------------------------------------------------------

const imageGuidance = (model) => model.image?.supportsGuidance !== false;
const imageNegative = (model) => model.image?.supportsNegativePrompt !== false;
// `hiresFixModelCapable && !hiresFixUnsupported` (ImageStudio); the toggle stays drawn but disabled otherwise.
const hiresFix = (model) => Boolean(model.ui?.img2img || model.family === "sdxl") && !hiresFixUnsupported(model);
const poseLibrary = (model) => Boolean(model.ui?.poseLibrary);
// ControlPanel renders when the backbone lists strict-control modes (`showControlPanel`).
const controlPanel = (model, env) => env.mode === "text_to_image" && supportedControlModes(model).length > 0;

const IMAGE = {
  envs: cross(BACKENDS, ["text_to_image", "edit_image", "image_to_image", "character_image"]),
  gates: {
    "image.model": everyModel,
    "advanced.resolution": everyModel,
    "image.count": everyModel,
    "image.seed": everyModel,
    "image.width": everyModel,
    "image.height": everyModel,
    "advanced.appearance": everyModel,
    "advanced.promptBatch": everyModel,
    // `showSchedulerShift = true` in ImageStudio.
    "advanced.schedulerShift": everyModel,
    // The upscale controls follow the chosen upscale engine, not the image model.
    "image.upscale.enabled": everyModel,
    "image.upscale.factor": everyModel,
    "image.upscale.engine": everyModel,
    "image.upscale.softness": everyModel,
    "image.upscale.scale": everyModel,
    "image.hiresFix.enabled": hiresFix,
    "image.hiresFix.steps": hiresFix,
    "image.hiresFix.denoisingStrength": hiresFix,
    "image.hiresFix.upscaleBy": hiresFix,
    "image.hiresFix.cfgScale": hiresFix,
    // `catalogTextEncoderOptions.length > 0`; the API fills `textEncoderOptions` per machine.
    "advanced.textEncoderModel": onThisMachine(TEXT_ENCODER_TEXT),
    // LossyAttentionControl draws nothing unless `lossyAttentionAvailable(backend, model)`.
    "advanced.lossyAttention": (model, env) => lossyAttentionAvailable(env.backend, model),
    "advanced.enhancePrompt": (model, env) => promptEnhancementAvailable({ model, backend: env.backend, mode: env.mode }),
    // Hidden for a fixed step count, unless MOSS acceleration (which sets its own steps) is on.
    "advanced.steps": (model) => fixedStepsForModel(model) == null || mossAccelerationAvailable(model),
    "advanced.guidanceScale": imageGuidance,
    // The menu always has "Model default"; MiniMax-H3-Image swaps it for its own sampler.
    "advanced.sampler": (model) => !supportsH3ImageSampler(model),
    "advanced.scheduler": everyModel,
    "advanced.guidanceMethod": (model, env) => guidanceMethodOptionsFromModel(model, env.backend).length > 1,
    "image.negativePrompt": imageNegative,
    "advanced.nag": (model) => Boolean(nagCapabilityForModel(model)),
    "advanced.decoder": (model, env) => (model.decoders?.byBackend?.[env.backend] ?? []).length > 0,
    // The toggle also needs the PiD checkpoint installed: machine state, left out.
    "advanced.usePid": (model) => pidToggleEligible(model),
    "advanced.pidTarget": (model) => pidToggleEligible(model),
    "advanced.poses": (model, env) => poseLibrary(model) || (controlPanel(model, env) && supportedControlModes(model).includes("pose")),
    "advanced.faceRestore": poseLibrary,
    "advanced.controlScale": controlPanel,
    "advanced.flux3_layout": (model) => isFlux3ImageModel(model),
    "advanced.mossImageEdit": (model, env) => isMossEdit(model, env.mode),
    "advanced.structuredPrompt": (model) => Boolean(model.structuredPrompt),
    // `showTierPicker`: more than one possible tier (an installed one is machine state).
    "advanced.quantTier": (model) => !sourcePrecisionLabel(model) && downloadTiers(model) > 1,
    "advanced.transparentBackground": (model) => showTransparencyToggle(model),
  },
  handRendered: {
    "advanced.quantTier": "the tier picker in the Model tab (ImageStudio.jsx, `showTierPicker`)",
  },
};

// ---- Document Studio ---------------------------------------------------------------------------

const DOCUMENT = {
  envs: [{}],
  gates: {
    "interleave.model": everyModel,
    "interleave.maxImages": everyModel,
    // `gpuOptions` always lists Auto, so the field always shows.
    "interleave.requestedGpu": everyModel,
    "advanced.systemMessage": everyModel,
    "advanced.imageGuidanceScale": everyModel,
    "interleave.width": everyModel,
    "interleave.height": everyModel,
  },
  handRendered: {
    "interleave.width": "the Size select (DocumentStudio.jsx, `INTERLEAVE_RESOLUTION_OPTIONS`)",
    "interleave.height": "the Size select (DocumentStudio.jsx, `INTERLEAVE_RESOLUTION_OPTIONS`)",
  },
};

// ---- Characters --------------------------------------------------------------------------------

// The angle-set and pose panels list `angleModels` / `poseModels` (CharacterStudio.jsx).
const characterGeneration = (model) => angleModelUsable(model, null) || poseModelUsable(model, null);
const characterPose = (model) => poseModelUsable(model, null);

const CHARACTER = {
  envs: [{}],
  gates: {
    "characterTest.prompt": everyModel,
    "characterTest.lookId": everyModel,
    "characterTest.model": everyModel,
    "characterTest.count": everyModel,
    "characterTest.resolution": everyModel,
    // CharacterAdvancedOptions (`useCharacterAdvancedOptions`).
    "advanced.ipAdapterScale": (model) => characterGeneration(model) && !model.ui?.hideReferenceStrength,
    "advanced.trueCfgScale": (model) => characterGeneration(model) && Boolean(model.ui?.variationStrength),
    "advanced.controlnetConditioningScale": (model) => characterGeneration(model) && Boolean(model.ui?.identityStructure),
    "advanced.guidanceScale": (model) => characterGeneration(model) && imageGuidance(model),
    "advanced.steps": characterGeneration,
    "advanced.sampler": characterGeneration,
    "advanced.scheduler": characterGeneration,
    "advanced.schedulerShift": characterGeneration,
    "image.seed": characterGeneration,
    "image.negativePrompt": (model) => characterGeneration(model) && imageNegative(model),
    "advanced.usePid": (model) => characterGeneration(model) && pidToggleEligible(model),
    "advanced.pidTarget": (model) => characterGeneration(model) && pidToggleEligible(model),
    // The pose panel (CharacterGenerationPanel in pose mode).
    "advanced.poses": characterPose,
    "advanced.faceRestore": characterPose,
    "advanced.controlScale": (model) => characterPose(model) && Boolean(model.ui?.poseControlScale),
  },
  handRendered: {},
};

// ---- Video Studio ------------------------------------------------------------------------------

const videoGuidance = (model) => model.video?.supportsGuidance !== false;
const ltx25 = (model) => isLtx25VideoModel(model);
const ltx23 = (model) => isLtx23PipelineModel(model);
// `nativeTierLane` (useVideoExecutionTier): MLX always, candle with a shipped variant ladder.
const nativeTierLane = (model, env) => !sourcePrecisionLabel(model) && (env.backend === "mlx" || (env.backend === "candle" && candleVideoTierPickerAvailable(model)));

const VIDEO = {
  envs: cross(BACKENDS, VIDEO_MODES),
  available: (model, env) => videoModelServesMode(model, env.mode, null),
  gates: {
    "video.model": everyModel,
    "advanced.resolution": everyModel,
    "video.duration": everyModel,
    "video.fps": everyModel,
    // `styleAxisAvailable` (VideoStudio): no style axis for a promptless or booru-tag model.
    "advanced.appearance": (model) => !model.promptless && model.captionStyle !== "tags",
    "advanced.schedulerShift": everyModel,
    "advanced.steps": everyModel,
    "advanced.sampler": everyModel,
    "advanced.scheduler": everyModel,
    "video.seed": everyModel,
    // `showQualitySegment`: only the SVD adapter reads `quality`.
    "video.quality": (model) => model.adapter === "svd_video",
    "advanced.quantTier": (model, env) => nativeTierLane(model, env) && downloadTiers(model) > 0,
    // `showTorchQuantization`: candle, torch quantization variants, and no native tier ladder. The
    // catalog's Wan 2.2 models list variants but take the tier picker on candle instead.
    "advanced.quantization": onThisMachine(
      "none of the catalog's video models on this version: the Wan 2.2 models that list torch quantization variants use the quality tier picker instead. It appears on Windows or Linux for a video model that lists torch quantization variants but ships no Windows or Linux tier downloads, such as an imported checkpoint.",
    ),
    // `supportsPromptEnhancement && supportsTextEncoderSelection`; the API fills the options per machine.
    "advanced.textEncoderModel": onThisMachine(TEXT_ENCODER_TEXT),
    // `supportsPromptEnhancement`: a text encoder to choose, or LTX-2.5's stock enhancer on a Mac.
    "advanced.enhancePrompt": onThisMachine(
      "LTX-2.5 on a Mac, through its separately downloaded stock enhancer, and any other video model once SceneWorks finds an installed text encoder that fits it.",
    ),
    "advanced.lossyAttention": (model, env) => lossyAttentionAvailable(env.backend, model),
    "advanced.lightning": (model) => wanLightningAvailable(model),
    "advanced.veda": (model) => modelIsMinimaxH3(model),
    "advanced.ltxPipeline": ltx23,
    "advanced.distilledVariant": ltx23,
    "advanced.precision": (model) => ltx23(model) && !sourcePrecisionLabel(model),
    "advanced.transformerVariant": ltx25,
    "advanced.vaeDecoder": ltx25,
    "advanced.autoDuration": ltx25,
    "advanced.autoDurationMinSeconds": ltx25,
    "advanced.autoDurationMaxSeconds": ltx25,
    "advanced.temporalUpsampleRounds": ltx25,
    "advanced.guidanceScale": videoGuidance,
    // `showClipStrength` (VideoStudio).
    "advanced.videoConditioningStrength": (model, env) =>
      (["extend_clip", "video_bridge"].includes(env.mode) && !isMinimaxH3CatalogModel(model.id)) ||
      (env.mode === "video_to_video" && model.adapter === "krea_realtime"),
    "advanced.bridgeRightVideoConditioningStrength": (model, env) => env.mode === "video_bridge" && !isMinimaxH3CatalogModel(model.id),
    // `showsLegacyLtxGuidanceControls`: the legacy LTX adapter only, never LTX-2.5.
    "advanced.videoCfgGuidanceScale": (model) => model.adapter === "ltx_video" && !ltx25(model),
    "advanced.videoStgGuidanceScale": (model) => model.adapter === "ltx_video" && !ltx25(model),
    "advanced.videoRescaleScale": (model) => model.adapter === "ltx_video" && !ltx25(model),
    // LTX-2.5 takes a negative prompt on its Dev transformer only, which the user can pick.
    "video.negativePrompt": (model) => ltx25(model) || model.video?.supportsNegativePrompt !== false,
    "video.personTrackId": (model, env) => env.mode === "replace_person",
    "video.replacementMode": (model, env) => env.mode === "replace_person" && replacementModeApplies(model.id),
    // The video upscale panel upscales an existing clip; it does not depend on the video model.
    "videoUpscale.softness": everyModel,
  },
  handRendered: {
    "advanced.quantTier": "the tier picker in the Model tab (useVideoExecutionTier `showTierPicker`)",
    "advanced.steps": "SamplingStepsField in the Sampling tab (VideoSamplingSettings.jsx)",
    "advanced.sampler": "SamplerSchedulerFields in the Sampling tab (VideoSamplingSettings.jsx)",
    "advanced.scheduler": "SamplerSchedulerFields in the Sampling tab (VideoSamplingSettings.jsx)",
    "video.seed": "SamplingSeedField in the Sampling tab (VideoSamplingSettings.jsx)",
    "video.quality": "the quality segment in the Sampling tab (VideoSamplingSettings.jsx, `showQualitySegment`)",
  },
};

// ---- Audio Studio ------------------------------------------------------------------------------

// `songModel` (AudioStudio): a segmented-lyrics model on the Music tab.
const songModel = (model, env) => env.mode === "music" && isSegmentedSongModel(model);
const audioBlock = (model) => (model.audio && typeof model.audio === "object" ? model.audio : {});

const AUDIO = {
  envs: AUDIO_MODES.map((mode) => ({ mode })),
  // `modelsForMode` (useAudioModelSelection).
  available: (model, env) => audioModelServesMode(model, env.mode) && (env.mode !== "voiceclone" || isVoiceCloneConverter(model)),
  gates: {
    "audio.model": everyModel,
    "audio.seed": everyModel,
    "audio.voice": (model, env) => env.mode === "speech" && (audioBlock(model).voices ?? []).length > 0,
    "audio.language": (model, env) => DURATION_MODES.has(env.mode) && (audioBlock(model).languages ?? []).length > 0,
    "audio.targetDurationSecs": (model, env) => DURATION_MODES.has(env.mode) && Number.isFinite(audioBlock(model).maxDurationSecs) && !songModel(model, env),
    "audio.bpm": (model, env) => env.mode === "music" && !songModel(model, env),
    "audio.musicalKey": (model, env) => env.mode === "music" && !songModel(model, env),
    "audio.lyrics": (model, env) => env.mode === "music" && !songModel(model, env),
    "audio.segments": songModel,
    // `showEditModes`: the Music tab for a model that lists edit modes.
    "audio.editRegionStartSecs": (model, env) => env.mode === "music" && (audioBlock(model).editModes ?? []).length > 0,
    "audio.editRegionEndSecs": (model, env) => env.mode === "music" && (audioBlock(model).editModes ?? []).length > 0,
    "audio.editStrength": (model, env) => env.mode === "music" && (audioBlock(model).editModes ?? []).length > 0,
    // Drawn twice: the sampling knob (`showGuidance`) and the song-model guidance (`songModel`).
    "audio.guidance": (model, env) =>
      SAMPLING_KNOB_MODES.has(env.mode) || (env.mode === "music" && Boolean(audioBlock(model).supportsGuidance)) || songModel(model, env),
    "audio.schedulerShift": (model) => Boolean(audioBlock(model).supportsSchedulerShift),
    "audio.steps": (model, env) => SAMPLING_KNOB_MODES.has(env.mode) || (env.mode === "music" && !songModel(model, env)),
    "audio.guidanceEnabled": songModel,
    "audio.maxNewTokensPerSegment": songModel,
    "audio.repetitionPenalty": songModel,
    "audio.outputLimiter": (model, env) => songModel(model, env) && audioBlock(model).supportsOutputLimiter === true,
    "audio.negativePrompt": (model) => Boolean(audioBlock(model).supportsNegativePrompt),
    // YueReferenceBand: an in-context-learning song model.
    "audio.iclStartSecs": (model, env) => env.mode === "music" && isIclSongModel(model),
    "audio.iclEndSecs": (model, env) => env.mode === "music" && isIclSongModel(model),
    // The Song Lab surface (`surface === "yue2"`) runs the symbolic-song model, which no mode tab lists.
    "yue2.kind": standalone((model) => audioBlock(model).supportsSymbolicSong === true),
  },
  handRendered: {},
};

import { TRAINING } from "./trainingControlGates.js";

export const STUDIO_CONTROL_GATES = Object.freeze({
  image: IMAGE,
  document: DOCUMENT,
  character: CHARACTER,
  video: VIDEO,
  audio: AUDIO,
  training: TRAINING,
});
