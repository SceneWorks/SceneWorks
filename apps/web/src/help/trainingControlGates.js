// Training Studio gates for the model settings reference (SW-7497): which training targets draw
// each option. Kept in a training module so option-source checks read its `advanced` keys as
// training options. studioControlGates.js collects it with the other studios.
import { everyModel } from "./controlGateHelpers.js";
import {
  bodyLosses,
  gradientCheckpointingUnsupported,
  isFullFinetuneNetworkType,
  isProdigyOptimizer,
  latentPerceptualLosses,
  rangeOptions,
  targetSupportsBodyLoss,
  targetSupportsDepthAnchoring,
  targetSupportsFaceLandmarkLoss,
  targetSupportsGradientNoise,
  targetSupportsIdentityLoss,
  targetSupportsLatentLoss,
  targetSupportsResolutionBuckets,
  targetSupportsSubjectMaskLoss,
  targetSupportsWeightNoise,
} from "../training/trainingConfig.js";
import { IRIS_OPTION_SPECS, irisObjective } from "../training/irisOptions.js";
import { IRIS_CURRICULA_SPECS } from "../training/irisCurricula.js";
import { IRIS_TASK_SPECS } from "../training/irisTaskOptions.js";

// ---- Training Studio ---------------------------------------------------------------------------
// The "model" is a training target. ConfigureJobPanel draws every option without its appliesWhen,
// under `visible:` flags and JSX conditions on the selected target; the Iris panels draw the keys of
// their objective's option tables (IrisTrainingOptions / IrisCurriculaOptions for generation,
// IrisTaskOptions for depth and restoration).

const objectiveOf = (target) => irisObjective(target);
const irisTask = (target) => ["depth", "restoration"].includes(objectiveOf(target));
const networkTypes = (target) => rangeOptions(target.limits, "networkTypes");
// Some network type other than a full fine-tune: rank, alpha and the output scope belong to adapters.
const adapterPossible = (target) => networkTypes(target).length === 0 || networkTypes(target).some((type) => !isFullFinetuneNetworkType(type));
const isMoss = (target) => target.kernel === "moss_image_lora";
// The LTX-2.5 workflow section (`ltxWorkflows.length`).
const ltxWorkflows = (target) => Boolean(target.ui?.ltxWorkflowPlans) && (target.limits?.ltxWorkflows ?? []).length > 0;
// `showTrainingAdapter`: the draft names a training adapter repo, which comes from the target's presets.
const presetsOf = (target, env) => (env.catalog?.trainingPresets?.presets ?? []).filter((preset) => preset.targetId === target.id);
const trainingAdapter = (target, env) =>
  Boolean(target.defaults?.advanced?.trainingAdapterRepo) || presetsOf(target, env).some((preset) => Boolean(preset.config?.advanced?.trainingAdapterRepo));

// The auxiliary losses (`auxLosses`): a toggle, its knobs while on, and loss-specific extras.
const AUX_LOSSES = [
  ["depthAnchoring", targetSupportsDepthAnchoring],
  ...bodyLosses.map((loss) => [loss.prefix, (target) => targetSupportsBodyLoss(target, loss)]),
  ["identityLoss", targetSupportsIdentityLoss],
  ["faceLandmarkLoss", targetSupportsFaceLandmarkLoss],
  ...latentPerceptualLosses.map((loss) => [loss.prefix, (target) => targetSupportsLatentLoss(target, loss)]),
];
const auxLossGate = (key) => AUX_LOSSES.find(([prefix]) => key.startsWith(prefix) && /^[A-Z]/.test(key.slice(prefix.length)))?.[1];

// Iris: a key of an objective's option table, at that objective's option id.
const IRIS_GENERATION_KEYS = new Set([...Object.keys(IRIS_OPTION_SPECS), ...Object.keys(IRIS_CURRICULA_SPECS)]);
const irisKeyGate = (id) => {
  const restore = id.match(/^training\.advanced\.iris_restore\.(.+)$/);
  if (restore) return (target) => objectiveOf(target) === "restoration" && restore[1] in IRIS_TASK_SPECS.restoration;
  const key = id.match(/^training\.advanced\.iris\.(.+)$/)?.[1];
  if (!key) return undefined;
  return (target) =>
    (objectiveOf(target) === "generation" && IRIS_GENERATION_KEYS.has(key)) || (objectiveOf(target) === "depth" && key in IRIS_TASK_SPECS.depth);
};

const notIrisTask = (target) => !irisTask(target);
export const TRAINING = {
  envs: [{}],
  gates: {
    "training.targetId": everyModel,
    "training.datasetId": everyModel,
    "training.presetId": everyModel,
    "training.qualityPreset": everyModel,
    "training.outputName": everyModel,
    "training.config.steps": everyModel,
    "training.config.saveEvery": everyModel,
    "training.advanced.sampleEvery": everyModel,
    "training.requestedGpu": everyModel,
    "training.config.batchSize": everyModel,
    "training.config.gradientAccumulation": everyModel,
    "training.config.optimizer": everyModel,
    // Shown while the optimizer is Prodigy, so for every target that offers it.
    "training.advanced.optimizerDCoef": (target) => rangeOptions(target.limits, "optimizers").some(isProdigyOptimizer),
    "training.config.learningRate": everyModel,
    "training.advanced.weightDecay": everyModel,
    "training.advanced.lrScheduler": everyModel,
    "training.advanced.lrWarmupSteps": everyModel,
    "training.advanced.lossType": everyModel,
    "training.advanced.mixedPrecision": everyModel,
    // `producesModel ? explanation : picker`: a full fine-tune or an Iris task produces a model.
    "training.outputScope": (target) => !irisTask(target) && adapterPossible(target),
    "training.config.triggerWord": notIrisTask,
    "training.advanced.sampleCount": notIrisTask,
    "training.advanced.sampleSteps": notIrisTask,
    "training.advanced.sampleGuidanceScale": notIrisTask,
    "training.advanced.samplePrompts": notIrisTask,
    "training.advanced.timestepType": notIrisTask,
    "training.advanced.timestepBias": notIrisTask,
    // `!(irisTask && isFullFinetune)`.
    "training.config.rank": (target) => !irisTask(target) || adapterPossible(target),
    "training.config.alpha": (target) => !irisTask(target) || adapterPossible(target),
    "training.config.resolution": (target) => objectiveOf(target) !== "depth",
    // `isMossTrainingTarget`.
    "training.advanced.modelOptions": isMoss,
    "training.advanced.loraTargetModules": isMoss,
    "training.advanced.cacheLatents": isMoss,
    "training.advanced.cacheTextEmbeddings": isMoss,
    "training.config.seed": isMoss,
    // TrainingStudio: `showNetworkType`, `baseTierOptions`, `isLokrNetwork`, `showTrainingAdapter`.
    "training.advanced.networkType": (target) => networkTypes(target).length > 1,
    "training.advanced.decomposeFactor": (target) => networkTypes(target).length > 1 && networkTypes(target).includes("lokr"),
    "training.advanced.baseTier": (target) => rangeOptions(target.limits, "baseTiers").length > 0,
    "training.advanced.trainingAdapterVersion": trainingAdapter,
    // Hidden where the trainer never implements it; a lane outside `gradientCheckpointingLanes` is machine state.
    "training.advanced.gradientCheckpointing": (target) => !gradientCheckpointingUnsupported(target, null),
    "training.advanced.weightNoiseSigma": targetSupportsWeightNoise,
    "training.advanced.gradientNoiseEta": targetSupportsGradientNoise,
    "training.advanced.gradientNoiseGamma": targetSupportsGradientNoise,
    "training.advanced.resolutionBuckets": targetSupportsResolutionBuckets,
    "training.advanced.subjectMaskLoss": targetSupportsSubjectMaskLoss,
    "training.advanced.subjectMaskBackgroundWeight": targetSupportsSubjectMaskLoss,
    "training.advanced.subjectMaskSubjectWeight": targetSupportsSubjectMaskLoss,
    "training.advanced.normalRestrictToSubject": (target) =>
      target.ui?.subjectRestrictedNormalLoss !== false && targetSupportsBodyLoss(target, bodyLosses.find((loss) => loss.prefix === "normal")),
    "training.advanced.flux3": (target) => target.family === "flux3",
    "training.advanced.ltxWorkflow": ltxWorkflows,
    "training.advanced.ltxVideo": ltxWorkflows,
    "training.advanced.ltxAudio": ltxWorkflows,
    "training.advanced.ltxValidation": ltxWorkflows,
    // IrisTrainingOptions (generation) and IrisTaskOptions (depth, restoration) both draw it.
    "training.advanced.resumeFromJobId": (target) => Boolean(objectiveOf(target)),
    // IrisTrainingOptions for a full fine-tune; IrisTaskOptions for depth.
    "training.advanced.loadFromJobId": (target) =>
      (objectiveOf(target) === "generation" && networkTypes(target).some(isFullFinetuneNetworkType)) || objectiveOf(target) === "depth",
    "training.advanced.depthInit": (target) => objectiveOf(target) === "depth",
  },
  // The aux-loss knobs (`depthAnchoringWeight`, `normalMinT`, ...) and the Iris option tables.
  match: (id) => auxLossGate(id.replace(/^training\.advanced\./, "")) ?? irisKeyGate(id),
  handRendered: {},
};
