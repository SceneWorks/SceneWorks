import { portableFeedbackBlocks, portableFeedbackStatus } from "../../portableFeedbackState.js";
import React from "react";

import { AdvancedSection } from "../../components/AdvancedSection.jsx";
import { Icon } from "../../components/Icons.jsx";
import { RequiredModelsNotice } from "../../components/RequiredModelsNotice.jsx";
import { WorkPanel } from "../../components/WorkPanel.jsx";
import { HelpLink } from "../../help/HelpLink.jsx";
import { safeExternalUrl } from "../../urls.js";
import { DatasetDoctorReadout } from "./DatasetDoctor.jsx";
import { IrisTaskOptions } from "./IrisTaskOptions.jsx";
import { IrisTrainingOptions } from "./IrisTrainingOptions.jsx";
import { IrisCurriculaOptions } from "./IrisCurriculaOptions.jsx";
import { invalidProps, ReadyPill, ValidationSummary } from "../../validation/Validation.jsx";
import { issue } from "../../validation/issues.js";
import { numberFromDraft } from "../../training/drafts.js";
import {
  choiceOptionsForTarget,
  gradientCheckpointingLanes,
  gradientCheckpointingUnsupported,
  lossTypeOptions,
  ltx25WorkflowPlan,
  networkTypeLabel,
  baseTierLabel,
  isProdigyOptimizer,
  optimizerLabel,
  optionLabel,
  qualityPresetLabel,
  rangeOptions,
  randomTrainingSeed,
  resolutionBucketRepeatsMax,
  resolutionBucketsMax,
  resolutionBucketStride,
  seedResolutionBuckets,
  targetSupportsResolutionBuckets,
  subjectMaskCoverage,
  subjectMaskWeightMax,
  targetSupportsSubjectMaskLoss,
  timestepBiasOptions,
  timestepTypeOptionsForTarget,
  targetSupportsWeightNoise,
  gradientNoiseEtaMax,
  gradientNoiseEtaSuggested,
  gradientNoiseGammaDefault,
  gradientNoiseGammaMax,
  targetSupportsGradientNoise,
  weightNoiseSigmaMax,
  weightNoiseSigmaSuggested,
  depthAnchoringEnabled,
  targetSupportsDepthAnchoring,
  auxModelsInstallNote,
  depthAnchoringEveryDefault,
  depthAnchoringEveryMax,
  depthAnchoringModelLabels,
  depthAnchoringModelOptions,
  depthAnchoringWeightMax,
  depthAnchoringWeightSuggested,
  latentLossEnabled,
  latentPerceptualLosses,
  targetSupportsLatentLoss,
  bodyLosses,
  bodyLossEnabled,
  bodyLossEveryDefault,
  bodyLossEveryMax,
  bodyLossWeightMax,
  bodyLossWeightSuggested,
  bodyShapeMinCosDefault,
  targetSupportsBodyLoss,
  faceLandmarkLossEnabled,
  faceLossEveryDefault,
  faceLossEveryMax,
  faceLossWeightMax,
  faceLossWeightSuggested,
  identityLossEnabled,
  identityLossMinCosDefault,
  identityLossReferenceLabels,
  identityLossReferenceOptions,
  targetSupportsFaceLandmarkLoss,
  targetSupportsIdentityLoss,
} from "../../training/trainingConfig.js";
import { irisFloorSummary, irisMemoryFloors, irisObjective, irisUpstreamPromptsOn } from "../../training/irisOptions.js";
import { irisFloorSize } from "../../training/irisTaskOptions.js";
import { GeneratedOptionControl, GeneratedOptionDisclosure } from "../../optionPanels/GeneratedOptionControl.jsx";
import { GeneratedOptionPanel } from "../../optionPanels/GeneratedOptionPanel.jsx";
import { TRAINING_OPTION_REGISTRY } from "../../optionPanels/trainingSchema.js";
import { buildOptionContext } from "../../optionPanels/predicates.js";

const TRAINING_FIELD_SPEC_OVERRIDES = {
  precision: "training.advanced.mixedPrecision",
  captionDropoutRate: "training.advanced.modelOptions",
};

function trainingSpec(field) {
  const override = TRAINING_FIELD_SPEC_OVERRIDES[field];
  if (override) return TRAINING_OPTION_REGISTRY.require(override);
  return (
    TRAINING_OPTION_REGISTRY.byId(`training.advanced.${field}`) ??
    TRAINING_OPTION_REGISTRY.byId(`training.config.${field}`) ??
    TRAINING_OPTION_REGISTRY.require(`training.${field}`)
  );
}

// A number input bound to the config-draft key `field` (`draft` = { configDraft, configValidity,
// updateConfigDraft }), outlined when a validation chip names it. `input` overrides min/type and adds
// max/step/placeholder.
function DraftNumber({ draft, field, label, title, min = "0", max, step, placeholder, ...input }) {
  return (
    <GeneratedOptionControl
      binding={{
        inputProps: input,
        label,
        max,
        min,
        onChange: (value) => draft.updateConfigDraft(field, value),
        placeholder,
        renderer: "number",
        step,
        tooltip: title,
        validationField: field,
        value: draft.configDraft[field] ?? "",
      }}
      spec={trainingSpec(field)}
      validationSummary={draft.configValidity}
    />
  );
}

// One training-technique checkbox (epic 2123); `invalid` is the invalidProps of the key it sets.
function TechniqueToggle({ field, label, title, invalid, checked, onChange, ...input }) {
  const spec = field ? trainingSpec(field) : null;
  if (spec) {
    return (
      <GeneratedOptionControl
        binding={{
          className: "training-checkbox-field",
          inputProps: input,
          invalid,
          label,
          onChange: (next) => onChange?.({ target: { checked: next } }),
          renderer: "checkbox",
          tooltip: title,
          value: Boolean(checked),
        }}
        spec={spec}
      />
    );
  }
  return (
    <label className="training-checkbox-field" title={title}>
      <input checked={checked} onChange={onChange} type="checkbox" {...input} {...invalid} />
      {label}
    </label>
  );
}

// The weight / noise window / alternation knobs of one auxiliary loss (an entry of the panel's
// `auxLosses`), shown while the loss is on, plus its loss-specific `afterWeight` / `after` controls.
function AuxLossKnobs({ loss, draft }) {
  const { prefix, stem, noun, window: bounds } = loss;
  return (
    <>
      <DraftNumber
        draft={draft}
        field={`${prefix}Weight`}
        label={loss.weightLabel ?? `${stem} weight`}
        max={loss.weightMax}
        step={loss.weightStep ?? "0.01"}
        title={loss.weightTitle}
      />
      {loss.afterWeight}
      <DraftNumber
        draft={draft}
        field={`${prefix}MinT`}
        label={`${stem} window min`}
        max="1"
        placeholder={String(bounds[0])}
        step="0.05"
        title={`Lowest noise level (0 = clean image, 1 = pure noise) at which the ${noun} applies. Empty = ${bounds[0]}.`}
      />
      <DraftNumber
        draft={draft}
        field={`${prefix}MaxT`}
        label={`${stem} window max`}
        max="1"
        placeholder={String(bounds[1])}
        step="0.05"
        title={`Highest noise level at which the ${noun} applies. Empty = ${bounds[1]}.`}
      />
      <DraftNumber
        draft={draft}
        field={`${prefix}Every`}
        label={`${stem} every N steps`}
        max={loss.everyMax}
        min="1"
        placeholder={String(loss.everyDefault)}
        step="1"
        title={
          loss.everyTitle ??
          `Every Nth step trains the ${noun} alone; the steps between train the normal loss. 1 adds ${loss.everyIt ?? "it"} to every step instead.`
        }
      />
      {loss.after}
    </>
  );
}

// Configure-training-job panel. The Purpose zone of the Training Studio under the
// page-frame standard (sc-10475): one work-panel holding the twelve basic plan
// fields, the Advanced disclosure with every remaining knob, and the actions row.
// All state and handlers are owned by the TrainingStudio screen and passed in.
//
// The basic grid holds the twelve fields the design calls out. Two deviations from
// its literal ordering: the "Base model" slot is our `Target` select (every target
// maps 1:1 to a base model and names it in its own label; the payload carries
// `targetId` alone and the server resolves the base), and `Quality` sits beside
// `Preset` because it is a tier OF the preset, not an independent axis. GPU is a
// runtime routing knob rather than part of the plan, so it lives in Advanced.
//
// The actions row is deliberately just Reset defaults + Start training (sc-10492).
// The preset-value strip, the run-mode select and the dry-run explainer all read as
// noise around the one button that matters. Readiness shows in the head's Ready /
// Needs input pill and in the disabled Start button.
//
// `configValidity` is the whole validation summary (epic 10644): the same object gates
// Start, tones the pill, fills the chip row, and outlines the inputs the chips name.
// Missing-field hints stay suppressed — you can see an empty field — but a cleared
// number leaves nothing on screen to explain the dead button (sc-10501).
export function ConfigureJobPanel({
  setActiveView,
  configValidity,
  trainingTargetsError,
  trainingPresetsError,
  configError,
  configMessage,
  selectedTarget,
  setSelectedTargetId,
  trainingTargets,
  macTargetBlocked,
  // Why a blocked target is blocked, as the option suffix (sc-24161: off-Mac vs on-Mac gates).
  targetBlockedLabel = () => " — not on Mac (Cuda only)",
  updateSelectedPreset,
  updateQualityTier,
  selectedPreset,
  targetPresets,
  openDataset,
  activeDataset,
  datasets,
  updateConfigDraft,
  configDraft,
  outputScopes,
  qualityTiers,
  gpuOptions,
  showAdvancedConfig,
  setShowAdvancedConfig,
  showNetworkType,
  networkTypeOptions,
  baseTierOptions = [],
  macLokrOnWanBlocked,
  isLokrNetwork,
  isFullFinetune,
  visibleOptimizerOptions,
  visibleLrSchedulerOptions,
  showTrainingAdapter,
  // The draft's de-distill adapter (`trainingConfig.trainingAdapters` entry), or null.
  trainingAdapter = null,
  visibleTrainingAdapterVersions,
  visibleResolutionOptions,
  submittingJob,
  trainingRefusal,
  trainingFeedback,
  resetConfigDefaults,
  submitTrainingJob,
  configSnapshot,
  // sc-8942 (F-140): grouped Dataset Doctor readout props (report/loading + the six
  // fix-action callbacks), shared verbatim with DatasetEditorPanel. Spread straight onto
  // DatasetDoctorReadout below. Whether readiness blocks the run is now one of
  // `configValidity`'s issues (sc-10648), so there is no separate readiness prop.
  datasetDoctor,
  // Preprocessor models this run needs but doesn't have (modelEligibility.missingRequiredModels).
  // A pose control branch renders its condition with DWPose, whose resolver is cache-only since
  // epic 17625 — so without it the run reaches the worker and dies there. The same list is folded
  // into `configValidity` by the screen, which is what actually blocks Start training; this only
  // renders the offer. Empty for every LoRA target.
  missingTrainingBase = null,
  onDownloadTrainingBase,
  missingControlModels = [],
  // The de-distill training adapter this run's selected version needs but doesn't have (sc-25213);
  // folded into `configValidity` by the screen, rendered here as the download offer.
  missingTrainingAdapterModels = [],
  // The SAM3 Person Segmenter, when this run must generate missing subject masks and it is not
  // installed (sc-2124); folded into `configValidity` by the screen, rendered here as the offer.
  missingSubjectSegmenterModels = [],
  // The licence the selected target's base imposes on what is trained from it
  // (`trainingTargetLicense`, epic 24107 E12 — Qwen Image 2.1's Qwen RESEARCH licence), or null.
  // Rendered as a notice with a required acceptance; whether it blocks Start is one of
  // `configValidity`'s issues, folded in by the screen.
  targetLicense = null,
  licenseAcknowledged = false,
  onLicenseAcknowledgedChange,
  controlModelDownloadJobs = [],
  onDownloadModel,
  onOpenModels,
  onOpenQueue,
  onCancelJob,
  // Iris-3B (sc-25685): the previous runs a new run can resume / start from, the active dataset's
  // caption field names, the active training lane ("mlx" | "candle" | null = unknown) for the
  // declared memory floor, and the data-walk preflight result for the selected dataset/batch.
  irisContext = {},
  // Subject-masked loss (sc-24828): the active dataset's /subject-masks report (null = unknown)
  // and the screen's "Generate subject masks" action (saves the dataset, queues the SAM3 job).
  subjectMaskReport = null,
  onGenerateSubjectMasks,
}) {
  const portableField = trainingRefusal?.field?.replace(/^config\.(advanced\.)?/, "").replace(/^advanced\./, "");
  const displayValidity = trainingRefusal ? {
    ...configValidity,
    ready: false,
    surfaced: [...configValidity.surfaced, issue.error(portableField, trainingRefusal.detail)],
    invalidFields: new Set([...configValidity.invalidFields, portableField].filter(Boolean)),
  } : configValidity;
  // ControlNet training (epic 10159) reuses this panel: a `control_branch` target renders the
  // per-image control condition from the selected dataset (the data source) and trains a control
  // branch instead of a LoRA. Surface that so the run reads as ControlNet, not a mislabeled LoRA.
  const isControlTarget = selectedTarget?.outputKind === "control_branch";
  const isMossTrainingTarget = selectedTarget?.kernel === "moss_image_lora";
  const controlType =
    selectedTarget?.defaults?.advanced?.controlType ?? selectedTarget?.limits?.controlTypes?.[0] ?? "pose";
  const fullFinetuneConfig = isFullFinetune
    ? selectedTarget?.defaults?.advanced?.fullFinetuneConfig
    : null;
  const requiredFullPrecision = fullFinetuneConfig?.mixedPrecision;
  const fullCheckpointingUnsupported = fullFinetuneConfig?.gradientCheckpointing === false;
  // Adapter noise (epic 2123) is offered only where the target's trainer declares it — the targets
  // endpoint's `limits.supportsWeightNoise` / `limits.supportsGradientNoise` (every LoRA/LoKr target
  // since sc-24827; never the control-branch target) — elsewhere the run would be refused.
  // A toggle is checked for a positive value (a "0" draft is off); the input stays visible while the
  // draft holds any value so an out-of-range entry can be corrected in place (and typing "0.0…"
  // never unmounts the field mid-edit).
  const weightNoiseSupported = targetSupportsWeightNoise(selectedTarget);
  const weightNoiseEnabled = (numberFromDraft(configDraft.weightNoiseSigma) ?? 0) > 0;
  const weightNoiseInputVisible =
    weightNoiseSupported && String(configDraft.weightNoiseSigma ?? "").trim() !== "";
  // Gradient noise: the same on/visible split over eta; gamma is edited alongside it.
  const gradientNoiseSupported = targetSupportsGradientNoise(selectedTarget);
  const gradientNoiseEnabled = (numberFromDraft(configDraft.gradientNoiseEta) ?? 0) > 0;
  const gradientNoiseInputVisible =
    gradientNoiseSupported && String(configDraft.gradientNoiseEta ?? "").trim() !== "";
  // Multi-resolution buckets are on whenever the draft carries a row list (null = off).
  const resolutionBuckets = Array.isArray(configDraft.resolutionBuckets) ? configDraft.resolutionBuckets : null;
  const rectangularBuckets = Boolean(resolutionBuckets?.some((row) => Object.hasOwn(row ?? {}, "width")));
  // Offered only where the target's trainer on this platform declares buckets
  // (`limits.supportsResolutionBuckets`, withheld for LTX-2.5) — elsewhere the run would be refused.
  // A list carried onto an unsupported target keeps its toggle so it can be turned off.
  const resolutionBucketsSupported = targetSupportsResolutionBuckets(selectedTarget);
  // Bucket rows pick from the resolutions the target advertises (the API's menu, E6).
  const bucketResolutionOptions = rangeOptions(selectedTarget?.limits, "resolutions");
  const updateResolutionBucket = (index, key, value) =>
    updateConfigDraft(
      "resolutionBuckets",
      resolutionBuckets.map((row, rowIndex) => (rowIndex === index ? { ...row, [key]: value } : row)),
    );
  // Depth anchoring follows the same target-support mechanism (`limits.supportsDepthAnchoring`);
  // it is on whenever the draft carries a weight (empty = off), and its knobs appear while on.
  // Like the noise toggles, every decoded-x0 / latent loss toggle is gated on target support only:
  // on a combination the engine refuses (a full fine-tune, an LTX-2.5 workflow with no generated
  // video) the toggle stays visible and outlined, and the refusal — attached to its weight key, like
  // the API — blocks Start from the chip row until the user unticks it (epic 2123 review).
  // Body losses (sc-24832): each is offered only where the target's trainer on this platform
  // declares it and its weights are cataloged (`limits.supportsBodyProportionLoss` / …ShapeLoss /
  // …NormalLoss); on whenever the draft carries its weight, knobs shown while on.
  // The frozen models each body loss loads besides the x0 decoder (its help text's install note).
  const bodyLossModels = {
    bodyProportion: ["ViTPose+ Base"],
    bodyShape: ["ViTPose+ Base", "HybrIK ResNet-34"],
    normal: ["ViTPose+ Base", "Sapiens Normal 0.3B"],
  };
  // The face losses (sc-24831) follow the same target-support mechanism
  // (`limits.supportsIdentityLoss` / `limits.supportsFaceLandmarkLoss`); so do the latent-space
  // perceptual losses (sc-24833), one per entry of `latentPerceptualLosses`
  // (`limits.supportsVaeAnchorLoss` / `limits.supportsLatentLpipsLoss`).
  const latentLossHelp = {
    vaeAnchor: `Match the training image at several scales: the model's prediction is decoded and a frozen FLUX.2 VAE encoder compares its features with the training image's. ${auxModelsInstallNote(selectedTarget, ["the FLUX.2 VAE"])} Off by default.`,
    latentLpips:
      "A learned perceptual similarity measured directly on the latent (E-LatentLPIPS) between the model's prediction and the training image. Needs the E-LatentLPIPS weights for this model family installed. Off by default.",
  };
  // Subject-masked loss (sc-24828) is offered only where the target's trainer on this platform
  // declares it (`limits.supportsSubjectMaskLoss`); a carried-over `true` elsewhere blocks Start
  // through configValidation instead of rendering a toggle the run would refuse.
  const subjectMaskLossSupported = targetSupportsSubjectMaskLoss(selectedTarget);
  const subjectMaskLossEnabled = subjectMaskLossSupported && Boolean(configDraft.subjectMaskLoss);
  const maskCoverage = subjectMaskCoverage(subjectMaskReport);
  const [maskJobRequested, setMaskJobRequested] = React.useState(false);
  // A queued-generation note belongs to the dataset it was queued for.
  React.useEffect(() => setMaskJobRequested(false), [activeDataset?.id]);
  // The subject-restricted normal loss (sc-24832) reads the same per-image masks, so it gets the
  // same coverage readout and "Generate subject masks" action (once — under subject-masked loss
  // when that is on too).
  const restrictedNormalsOn =
    selectedTarget?.ui?.subjectRestrictedNormalLoss !== false &&
    Boolean(configDraft.normalRestrictToSubject) &&
    bodyLosses.some((loss) => loss.prefix === "normal" && bodyLossEnabled(configDraft, loss));
  const subjectMaskCoverageAffordance = (
    <>
      <p className="training-field-hint" data-testid="subject-mask-coverage">
        {maskCoverage
          ? `Subject masks: ${maskCoverage.usable} of ${maskCoverage.total} images${
              maskCoverage.empty ? ` (${maskCoverage.empty} found no subject)` : ""
            }.`
          : "Subject mask coverage is unknown until the dataset is saved."}
      </p>
      {maskCoverage?.ungenerated ? (
        <p className="training-field-hint" data-testid="subject-mask-autogenerate">
          {`${maskCoverage.ungenerated} image${maskCoverage.ungenerated === 1 ? "" : "s"} without a subject mask get${
            maskCoverage.ungenerated === 1 ? "s" : ""
          } one generated with SAM3 when training starts.`}
        </p>
      ) : null}
      {maskCoverage && !maskCoverage.complete && typeof onGenerateSubjectMasks === "function" ? (
        maskJobRequested ? (
          <p className="training-field-hint">
            Subject mask generation queued — coverage updates when the job finishes.
          </p>
        ) : (
          <button
            className="secondary-action"
            onClick={() => {
              setMaskJobRequested(true);
              onGenerateSubjectMasks();
            }}
            type="button"
          >
            Generate subject masks
          </button>
        )
      ) : null}
    </>
  );
  // Every decoded-x0 / latent auxiliary loss the target supports, in display order: its toggle
  // (label, help text, suggested weight) and the knobs shown while it is on (label stem, help-text
  // noun, bounds, default window and period, loss-specific extras).
  const draft = { configDraft, configValidity: displayValidity, updateConfigDraft };
  const auxLosses = [
    {
      prefix: "depthAnchoring",
      supported: targetSupportsDepthAnchoring(selectedTarget),
      on: depthAnchoringEnabled(configDraft),
      suggested: depthAnchoringWeightSuggested,
      toggleLabel: "Depth anchoring",
      toggleTitle: `Keep the character's 3D shape consistent: the model's prediction is decoded and a frozen depth model compares its depth to the training image's. ${auxModelsInstallNote(selectedTarget, ["a Depth Anything V2 model"])} Off by default.`,
      weightLabel: "Depth anchoring weight",
      weightTitle:
        "Depth anchoring loss weight. 0.1 is the suggested weight for the Small depth model; use a much smaller weight (around 0.001) with Large.",
      weightMax: depthAnchoringWeightMax,
      stem: "Depth",
      noun: "depth loss",
      window: [0, 1],
      everyMax: depthAnchoringEveryMax,
      everyDefault: depthAnchoringEveryDefault,
      everyIt: "the depth loss",
      afterWeight: (
        <label title={`Which Depth Anything V2 model judges the depth. ${auxModelsInstallNote(selectedTarget, ["the chosen Depth Anything V2 model"])}`}>
          Depth model
          <select
            onChange={(event) => updateConfigDraft("depthAnchoringModel", event.target.value)}
            value={configDraft.depthAnchoringModel ?? ""}
            {...invalidProps(displayValidity, "depthAnchoringModel")}
          >
            {depthAnchoringModelOptions.map((option) => (
              <option key={option} value={option}>
                {depthAnchoringModelLabels[option] ?? option}
              </option>
            ))}
          </select>
        </label>
      ),
    },
    ...bodyLosses.map((loss) => ({
      prefix: loss.prefix,
      supported: targetSupportsBodyLoss(selectedTarget, loss),
      on: bodyLossEnabled(configDraft, loss),
      suggested: bodyLossWeightSuggested,
      toggleLabel: `${loss.label} loss`,
      toggleTitle: `${loss.label} loss: the model's prediction is decoded and compared to the training image by a frozen body model; images with no person are skipped. ${auxModelsInstallNote(selectedTarget, bodyLossModels[loss.prefix])} Off by default.`,
      weightTitle: `${loss.label} loss weight. ${bodyLossWeightSuggested} is the suggested starting weight.`,
      weightMax: bodyLossWeightMax,
      stem: loss.label,
      noun: `${loss.label.toLowerCase()} loss`,
      window: loss.window,
      everyMax: bodyLossEveryMax,
      everyDefault: bodyLossEveryDefault,
      after: {
        bodyProportion: (
          <TechniqueToggle
            checked={Boolean(configDraft.bodyProportionIncludeHead)}
            label="Include head proportions"
            onChange={(event) => updateConfigDraft("bodyProportionIncludeHead", event.target.checked)}
            title="Also compare head proportions (nose-to-shoulders height, ear-to-ear width)."
          />
        ),
        bodyShape: (
          <DraftNumber
            draft={draft}
            field="bodyShapeMinCos"
            label="Body shape cosine gate"
            max="1"
            min="-1"
            placeholder={String(bodyShapeMinCosDefault)}
            step="0.05"
            title={`The shape loss only counts while the predicted body shape is already this similar (cosine) to the reference. Empty = ${bodyShapeMinCosDefault}.`}
          />
        ),
        normal: (
          <>
            {selectedTarget?.ui?.subjectRestrictedNormalLoss !== false ? (
              <TechniqueToggle
                checked={Boolean(configDraft.normalRestrictToSubject)}
                invalid={invalidProps(displayValidity, "normalRestrictToSubject")}
                label="Normals on the subject only"
                onChange={(event) => updateConfigDraft("normalRestrictToSubject", event.target.checked)}
                title="Average the normal loss over each image's subject mask only (needs a subject mask on every image; missing ones are generated with SAM3 when training starts)."
              />
            ) : null}
            {restrictedNormalsOn && !subjectMaskLossEnabled ? (
              <div className="training-subject-mask-loss" data-testid="restricted-normal-masks">
                {subjectMaskCoverageAffordance}
              </div>
            ) : null}
          </>
        ),
      }[loss.prefix],
    })),
    {
      prefix: "identityLoss",
      supported: targetSupportsIdentityLoss(selectedTarget),
      on: identityLossEnabled(configDraft),
      suggested: faceLossWeightSuggested,
      toggleLabel: "Identity loss",
      toggleTitle: `Keep the character's face: the model's prediction is decoded and a frozen face recognizer (ArcFace) compares the face to the training images'. Images without a detectable face are skipped. ${auxModelsInstallNote(selectedTarget, ["the InstantID face analysis stack"])} Off by default.`,
      weightTitle: "Identity loss weight. Upstream suggests starting between 0.01 and 0.1.",
      weightMax: faceLossWeightMax,
      stem: "Identity loss",
      noun: "identity loss",
      window: [0, 1],
      everyMax: faceLossEveryMax,
      everyDefault: faceLossEveryDefault,
      after: (
        <>
          <DraftNumber
            draft={draft}
            field="identityLossMinCos"
            label="Identity gate (min similarity)"
            max="1"
            min="-1"
            placeholder={String(identityLossMinCosDefault)}
            step="0.05"
            title="A step whose predicted face is no more similar to the reference than this (cosine, -1 to 1) adds no identity loss, so blobs that are not faces are never pushed. Empty = 0.2."
          />
          <label title="What each image's face is pulled toward: the average identity of every training image (steadier), or that image's own face.">
            Identity reference
            <select
              onChange={(event) => updateConfigDraft("identityLossReference", event.target.value)}
              value={configDraft.identityLossReference ?? ""}
              {...invalidProps(displayValidity, "identityLossReference")}
            >
              {identityLossReferenceOptions.map((option) => (
                <option key={option} value={option}>
                  {identityLossReferenceLabels[option] ?? option}
                </option>
              ))}
            </select>
          </label>
        </>
      ),
    },
    {
      prefix: "faceLandmarkLoss",
      supported: targetSupportsFaceLandmarkLoss(selectedTarget),
      on: faceLandmarkLossEnabled(configDraft),
      suggested: faceLossWeightSuggested,
      toggleLabel: "Face landmark loss",
      toggleTitle: `Keep the character's face shape: a frozen face-mesh model compares the predicted face's landmarks (jaw, lips, eyes, nose) to the training image's. ${auxModelsInstallNote(selectedTarget, ["the InstantID face analysis stack", "MediaPipe FaceMesh v2"])} Off by default.`,
      weightTitle: "Face landmark loss weight. Upstream suggests starting between 0.01 and 0.1.",
      weightMax: faceLossWeightMax,
      stem: "Face landmark loss",
      noun: "face landmark loss",
      window: [0, 1],
      everyMax: faceLossEveryMax,
      everyDefault: faceLossEveryDefault,
    },
    ...latentPerceptualLosses.map((loss) => ({
      prefix: loss.prefix,
      supported: targetSupportsLatentLoss(selectedTarget, loss),
      on: latentLossEnabled(configDraft, loss),
      suggested: loss.weightSuggested,
      toggleLabel: `${loss.label} loss`,
      toggleTitle: latentLossHelp[loss.prefix],
      weightTitle: `${loss.label} loss weight. ${loss.weightSuggested} is the starting weight.`,
      weightMax: loss.weightMax,
      weightStep: "0.1",
      stem: loss.label,
      noun: `${loss.label} loss`,
      window: [0, loss.maxTDefault],
      everyMax: loss.everyMax,
      everyDefault: loss.everyDefault,
      everyTitle: `1 adds the ${loss.label} loss to every step. N above 1 makes every Nth step train the ${loss.label} loss alone.`,
    })),
  ].filter((loss) => loss.supported);
  const visibleTimestepTypeOptions = timestepTypeOptionsForTarget(selectedTarget);
  // Limit-driven menus: a target that advertises the list gets exactly it; one that advertises a
  // single value (Iris: balanced bias, MSE loss) shows it read-only rather than offering a refusal.
  const visibleTimestepBiasOptions = choiceOptionsForTarget(selectedTarget, "timestepBiases", timestepBiasOptions);
  const visibleLossTypeOptions = choiceOptionsForTarget(selectedTarget, "lossTypes", lossTypeOptions);
  const advertisedPrecisions = choiceOptionsForTarget(selectedTarget, "mixedPrecisions", null);
  const checkpointingUnsupported = gradientCheckpointingUnsupported(selectedTarget, irisContext.trainingLane ?? null);
  const checkpointingLanes = gradientCheckpointingLanes(selectedTarget);
  const sampleCountRange = Array.isArray(selectedTarget?.limits?.sampleCount) ? selectedTarget.limits.sampleCount : null;
  // Iris (sc-25685): generation shows the generation options; depth / restoration (sc-25687 /
  // sc-25688) take no prompt, no sampler and no trigger word, and always produce a model.
  const objective = irisObjective(selectedTarget);
  const iris = objective === "generation";
  const irisTask = objective === "depth" || objective === "restoration";
  const depthTask = objective === "depth";
  const producesModel = isFullFinetune || irisTask;
  const upstreamPrompts = iris && irisUpstreamPromptsOn(configDraft);
  const floorSize = irisFloorSize(selectedTarget, configDraft);
  const pixelFloors = selectedTarget?.memoryFloors?.key === "microBatchPixels";
  const memoryFloors = objective
    ? irisMemoryFloors(
        selectedTarget,
        configDraft.networkType,
        floorSize,
        irisContext.trainingLane ?? null,
        // Generation's policy option; a depth / restoration run under the shared toggle reads the
        // same `full_ac` rows (irisOptions.js picks them only where the lane's table has them).
        iris
          ? configDraft.iris?.activation_checkpointing
          : configDraft.gradientCheckpointing && !checkpointingUnsupported
            ? "full"
            : undefined,
      )
    : [];
  const laneNames = { mlx: "MLX (Apple Silicon unified memory)", candle: "Candle/CUDA (GPU memory)" };
  // Restoration's paper default is a FULL fine-tune with the highest floors; the lighter LoRA arm is
  // offered up front (an explicit switch, never a silent one) with its own floor.
  const restoreLoraFloors =
    objective === "restoration" && isFullFinetune && (networkTypeOptions ?? []).includes("lora")
      ? irisMemoryFloors(selectedTarget, "lora", floorSize, irisContext.trainingLane ?? null)
      : [];
  const ltxWorkflows = selectedTarget?.ui?.ltxWorkflowPlans
    ? (selectedTarget?.limits?.ltxWorkflows ?? [])
    : [];
  const updateLtxWorkflow = (workflow) => {
    const plan = ltx25WorkflowPlan(selectedTarget, workflow);
    if (!plan) return;
    updateConfigDraft("ltxWorkflow", workflow);
    updateConfigDraft("ltxVideo", plan.video);
    updateConfigDraft("ltxAudio", plan.audio);
  };
  // The plan the run submits (the snapshot builds the same one): every condition value but the
  // tensor key is the workflow's own, which both LTX-2.5 trainers require, so it renders read-only.
  const ltxPlanView = ltxWorkflows.length
    ? ltx25WorkflowPlan(selectedTarget, configDraft.ltxWorkflow, configDraft.ltxVideo, configDraft.ltxAudio)
    : null;
  const ltxModalityView = (field) => ltxPlanView?.[field === "ltxVideo" ? "video" : "audio"] ?? null;
  const updateLtxTensorKey = (field, type, value) => {
    const modality = ltxModalityView(field);
    updateConfigDraft(field, {
      ...modality,
      conditions: (modality?.conditions ?? []).map((entry) =>
        entry.type === type ? { ...entry, tensorKey: value } : entry,
      ),
    });
  };
  const fixedByWorkflow = "Fixed by the workflow: both LTX-2.5 trainers refuse any other value.";
  const updateLtxValidation = (key, value) => {
    updateConfigDraft("ltxValidation", { ...(configDraft.ltxValidation ?? {}), [key]: value });
  };
  const optionContext = buildOptionContext({ target: selectedTarget ?? {} });
  const numericInput = (field, props = {}, validated = false) => (
    <input
      onChange={(event) => updateConfigDraft(field, event.target.value)}
      type="number"
      value={configDraft[field] ?? ""}
      {...props}
      {...(validated ? invalidProps(displayValidity, field) : {})}
    />
  );
  return (
    <WorkPanel
      className="training-config-panel"
      eyebrow="Configure the run"
      hint="Pick a captioned dataset from the Data Sets library, choose a target and a preset, then queue the plan."
      actions={
        <>
          <button className="secondary-action" onClick={() => setActiveView?.("LibraryDataSets")} type="button">
            <Icon.Library size={14} />
            Data Sets
          </button>
          <ReadyPill ready={displayValidity.ready} />
        </>
      }
    >
      {trainingTargetsError ? <p className="inline-warning">{trainingTargetsError}</p> : null}
      {trainingPresetsError ? <p className="inline-warning">{trainingPresetsError}</p> : null}
      {configError ? <p className="inline-warning">{configError}</p> : null}
      {configMessage ? <p className="inline-success">{configMessage}</p> : null}
      {!selectedTarget ? (
        <div className="empty-panel compact-panel">Training target registry unavailable <HelpLink topic="training-studio" anchor="configure-the-run" /></div>
      ) : (
        <div className="training-config-form" aria-label="Training job configuration">
          <GeneratedOptionPanel
            className="training-config-grid"
            context={optionContext}
            items={[
              {
                id: "training.datasetId",
                skipPredicate: true,
                binding: {
                  label: "Dataset",
                  leadingOptions: <option value="">Select a saved dataset</option>,
                  onChange: openDataset,
                  options: datasets.map((dataset) => ({
                    value: dataset.id,
                    label: dataset.name ?? dataset.id,
                  })),
                  renderer: "select",
                  validationField: "datasetId",
                  value: activeDataset?.id ?? "",
                },
              },
              {
                id: "training.targetId",
                skipPredicate: true,
                binding: {
                  label: "Target",
                  onChange: setSelectedTargetId,
                  options: trainingTargets.map((target) => {
                    const blocked = macTargetBlocked(target);
                    return {
                      disabled: blocked,
                      label: `${target.ui?.label ?? target.name}${blocked ? targetBlockedLabel(target) : ""}`,
                      value: target.id,
                    };
                  }),
                  renderer: "select",
                  validationField: "targetId",
                  value: selectedTarget.id,
                },
              },
              missingTrainingBase ? {
                key: "training-base-download",
                render: () => (
                  <div className="training-base-notice">
                    <RequiredModelsNotice
                      key={`${missingTrainingBase.model.id}:${missingTrainingBase.tier ?? "default"}`}
                      models={[missingTrainingBase.model]}
                      message={missingTrainingBase.message}
                      downloadLabel={missingTrainingBase.downloadable
                        ? missingTrainingBase.tier ? `Download ${missingTrainingBase.tier} tier` : "Download base model"
                        : "Unavailable"}
                      downloadJobs={controlModelDownloadJobs.filter((job) =>
                        (job.payload?.variant ?? "default") === (missingTrainingBase.tier ?? "default"))}
                      onDownload={missingTrainingBase.downloadable && onDownloadTrainingBase
                        ? (model) => onDownloadTrainingBase(model, { variant: missingTrainingBase.tier }) : undefined}
                      onCancelJob={onCancelJob}
                      onOpenModels={onOpenModels}
                      onOpenQueue={onOpenQueue}
                      requireDownloadJob
                    />
                  </div>
                ),
              } : null,
              {
                id: "training.presetId",
                skipPredicate: true,
                binding: {
                  label: "Preset",
                  leadingOptions: targetPresets.length ? null : <option value="">Target defaults</option>,
                  onChange: updateSelectedPreset,
                  options: targetPresets.map((preset) => ({
                    value: preset.id,
                    label: preset.name,
                  })),
                  renderer: "select",
                  validationField: "presetId",
                  value: selectedPreset?.id ?? "",
                },
              },
              /* Quality is a tier OF the preset (preset ids are
                 <target>.<recipe>.<optimizer>.<quality>), so it sits beside Preset and
                 picking a tier swaps in the sibling preset. Groups that ship a single
                 tier have nothing to choose, so the picker shows it read-only. */
              {
                id: "training.qualityPreset",
                skipPredicate: true,
                binding: {
                  disabled: qualityTiers.length < 2,
                  label: "Quality",
                  leadingOptions: qualityTiers.length ? null : (
                    <option value={configDraft.qualityPreset ?? ""}>
                      {qualityPresetLabel(configDraft.qualityPreset) || "Default"}
                    </option>
                  ),
                  onChange: updateQualityTier,
                  options: qualityTiers.map((preset) => ({
                    value: preset.qualityPreset,
                    label: qualityPresetLabel(preset.qualityPreset),
                  })),
                  renderer: "select",
                  validationField: "qualityPreset",
                  value: selectedPreset?.qualityPreset ?? configDraft.qualityPreset ?? "",
                },
              },
              {
                id: "training.outputName",
                skipPredicate: true,
                binding: {
                  /* sc-15036: the same target produces an adapter or a base checkpoint depending on
                     `networkType`, so the RUN decides this label, not the target alone. Kept as an
                     explicit three-way branch (rather than `outputKindLabel`) so a target that
                     declares no `outputKind` still reads "LoRA name" exactly as before. */
                  label: producesModel ? "Base checkpoint name" : isControlTarget ? "Control branch name" : "LoRA name",
                  onChange: (value) => updateConfigDraft("outputName", value),
                  renderer: "text",
                  validationField: "outputName",
                  value: configDraft.outputName ?? "",
                },
              },
              {
                id: "training.config.triggerWord",
                visible: !irisTask,
                skipPredicate: true,
                binding: {
                  label: "Trigger phrase",
                  onChange: (value) => updateConfigDraft("triggerWord", value),
                  renderer: "text",
                  validationField: "triggerWord",
                  value: configDraft.triggerWord ?? "",
                },
              },
              {
                id: "training.config.steps",
                skipPredicate: true,
                binding: {
                  label: "Steps",
                  onChange: (value) => updateConfigDraft("steps", value),
                  renderer: "number",
                  validationField: "steps",
                  value: configDraft.steps ?? "",
                },
              },
              {
                id: "training.config.saveEvery",
                skipPredicate: true,
                binding: {
                  label: "Checkpoint cadence",
                  onChange: (value) => updateConfigDraft("saveEvery", value),
                  renderer: "number",
                  validationField: "saveEvery",
                  value: configDraft.saveEvery ?? "",
                },
              },
              /* sc-15036: a full base fine-tune produces a MODEL, and the model catalog has one
                 global user manifest — there is no project-scoped model store to honour a "project"
                 scope with. Replace the picker with the explanation rather than leaving a control
                 that silently does nothing (the sc-14056 gradient-checkpointing precedent below). */
              producesModel
                ? {
                    key: "output-scope-global",
                    render: () => (
                      <label>
                        Output scope
                        <p className="training-field-hint">
                          Full base fine-tunes enter the global model library, available in every project. Only adapters support project scope.
                        </p>
                      </label>
                    ),
                  }
                : {
                    id: "training.outputScope",
                    skipPredicate: true,
                    binding: {
                      label: "Output scope",
                      leadingOptions: outputScopes.length ? null : (
                        <option value={configDraft.outputScope ?? ""}>{configDraft.outputScope || "Default"}</option>
                      ),
                      onChange: (value) => updateConfigDraft("outputScope", value),
                      options: outputScopes,
                      renderer: "select",
                      validationField: "outputScope",
                      value: configDraft.outputScope ?? "",
                    },
                  },
              {
                id: "training.advanced.sampleCount",
                visible: !irisTask,
                skipPredicate: true,
                binding: {
                  label: "Sample count",
                  max: sampleCountRange?.[1],
                  min: "0",
                  onChange: (value) => updateConfigDraft("sampleCount", value),
                  renderer: "number",
                  validationField: "sampleCount",
                  value: configDraft.sampleCount ?? "",
                },
              },
              {
                id: "training.advanced.sampleSteps",
                visible: !irisTask,
                skipPredicate: true,
                binding: {
                  hint:
                    isMossTrainingTarget && selectedTarget?.baseModel === "moss_image_sft" ? (
                      <span className="training-field-hint">
                        8 uses the DMD acceleration LoRA with guidance 1 and bf16 training. Use 30 or 50 with guidance 3 for ordinary checkpoint evaluation.
                      </span>
                    ) : null,
                  label: "Sample steps",
                  onChange: (value) => updateConfigDraft("sampleSteps", value),
                  renderer: "number",
                  validationField: "sampleSteps",
                  value: configDraft.sampleSteps ?? "",
                },
              },
              {
                id: "training.advanced.sampleEvery",
                skipPredicate: true,
                binding: {
                  hint: (
                    <span className="training-field-hint">
                      Every N training steps. 0 disables samples, even with sample prompts configured.
                    </span>
                  ),
                  label: "Sample cadence",
                  onChange: (value) => updateConfigDraft("sampleEvery", value),
                  renderer: "number",
                  validationField: "sampleEvery",
                  value: configDraft.sampleEvery ?? "",
                },
              },
              {
                id: "training.advanced.modelOptions",
                visible: Boolean(isMossTrainingTarget),
                skipPredicate: true,
                binding: {
                  hint: (
                    <span className="training-field-hint">
                      Fraction of training examples with the caption omitted. 0.05 means 5%.
                    </span>
                  ),
                  label: "Caption dropout",
                  max: "1",
                  min: "0",
                  onChange: (value) => updateConfigDraft("captionDropoutRate", value),
                  renderer: "number",
                  step: "0.01",
                  validationField: "captionDropoutRate",
                  value: configDraft.captionDropoutRate ?? "",
                },
              },
            ]}
            registry={TRAINING_OPTION_REGISTRY}
            validationSummary={displayValidity}
          />

          {memoryFloors.length ? (
            <p className="training-field-hint" aria-label="Memory floor">
              Memory floor: {irisFloorSummary(memoryFloors, laneNames)} for a{" "}
              {pixelFloors ? `${floorSize}-pixel micro-batch` : `${floorSize}px`} {isFullFinetune ? "full fine-tune" : "adapter"} run. On a Mac the floor must fit
              after the macOS/app memory reserve. A machine under its floor is refused before the model loads.
              {irisTask && selectedTarget.memoryFloors?.basis ? ` ${selectedTarget.memoryFloors.basis}` : null}
            </p>
          ) : null}
          {restoreLoraFloors.length ? (
            <p className="training-field-hint" aria-label="Lighter restoration option">
              The paper&apos;s full fine-tune is the default. A LoRA run (merged into the export) needs{" "}
              {irisFloorSummary(restoreLoraFloors, laneNames)}.{" "}
              <button className="secondary-action" onClick={() => updateConfigDraft("networkType", "lora")} type="button">
                Use LoRA instead
              </button>
            </p>
          ) : null}

          {irisTask ? (
            <>
              <IrisTaskOptions
                configDraft={configDraft}
                configValidity={displayValidity}
                objective={objective}
                onCheckDataset={activeDataset?.id ? irisContext.checkDataset : undefined}
                previousRuns={irisContext.previousRuns}
                updateConfigDraft={updateConfigDraft}
              />
              <RequiredModelsNotice
                detail="Training-only weights for the restoration loss."
                downloadJobs={controlModelDownloadJobs}
                feature="Iris restoration training"
                models={irisContext.missingResources ?? []}
                onCancelJob={onCancelJob}
                onDownload={onDownloadModel}
                onOpenModels={onOpenModels}
                onOpenQueue={onOpenQueue}
              />
            </>
          ) : null}

          {ltxWorkflows.length ? (
            <section className="training-control-note" aria-label="LTX-2.5 workflow">
              <strong>LTX-2.5 prepared workflow</strong>
              <label>
                Workflow
                <select
                  onChange={(event) => updateLtxWorkflow(event.target.value)}
                  value={configDraft.ltxWorkflow ?? ""}
                  {...invalidProps(displayValidity, "ltxWorkflow")}
                >
                  {ltxWorkflows.map((workflow) => (
                    <option key={workflow} value={workflow}>{optionLabel(workflow)}</option>
                  ))}
                </select>
              </label>
              {["ltxVideo", "ltxAudio"].map((field) => {
                const modality = ltxModalityView(field);
                if (!modality) return null;
                const fixed = (label, value) => (
                  <label title={fixedByWorkflow}>
                    {label}
                    <input readOnly value={value ?? ""} />
                  </label>
                );
                return (
                  <div key={field} className="training-advanced-grid">
                    <p><strong>{field === "ltxVideo" ? "Video" : "Audio"}</strong> · {modality.isGenerated ? "generated" : "conditioning only"}</p>
                    {(modality.conditions ?? []).map((entry, index) => (
                      <React.Fragment key={`${entry.type}-${index}`}>
                        {fixed(`${optionLabel(entry.type)} probability`, entry.probability)}
                        {["mask", "reference"].includes(entry.type) ? (
                          <label>
                            Tensor key
                            <input value={entry.tensorKey ?? ""}
                              onChange={(event) => updateLtxTensorKey(field, entry.type, event.target.value)} />
                          </label>
                        ) : null}
                        {["prefix", "suffix"].includes(entry.type) ? fixed("Temporal boundary", entry.temporalBoundary) : null}
                        {entry.type === "spatialCrop"
                          ? fixed("Spatial region (y1,x1,y2,x2)", entry.spatialRegion?.join(","))
                          : null}
                        {entry.type === "reference" ? (
                          <>
                            {fixed("Spatial scale factor", entry.spatialScaleFactor)}
                            {fixed("Temporal scale factor", entry.temporalScaleFactor)}
                          </>
                        ) : null}
                      </React.Fragment>
                    ))}
                  </div>
                );
              })}
              <GeneratedOptionDisclosure summary="Validation recipe">
                <div className="training-advanced-grid">
                  {[
                    ["width", "Width", 32, 4096, 32], ["height", "Height", 32, 4096, 32],
                    ["frames", "Frames", 1, 257, 8], ["fps", "FPS", 1, 120, 1],
                    ["steps", "Steps", 1, 100, 1], ["videoCfgScale", "Video CFG scale", 0, 20, 0.1],
                    ["audioCfgScale", "Audio CFG scale", 0, 20, 0.1], ["videoStgScale", "Video STG scale", 0, 20, 0.1],
                    ["audioStgScale", "Audio STG scale", 0, 20, 0.1], ["guidanceRescale", "Guidance rescale", 0, 1, 0.1],
                    ["videoModalityGuidanceScale", "Video modality guidance", 0, 20, 0.1],
                    ["audioModalityGuidanceScale", "Audio modality guidance", 0, 20, 0.1],
                  ].map(([key, label, min, max, step]) => (
                    <label key={key}>{label}<input min={min} max={max} step={step} type="number"
                      value={configDraft.ltxValidation?.[key] ?? ""}
                      onChange={(event) => updateLtxValidation(key, event.target.value)} /></label>
                  ))}
                  <label>STG block<input min="0" max="47" step="1" type="number" value={Array.isArray(configDraft.ltxValidation?.stgBlocks)
                    ? configDraft.ltxValidation.stgBlocks.join(",") : configDraft.ltxValidation?.stgBlocks ?? ""}
                    onChange={(event) => updateLtxValidation("stgBlocks", event.target.value)} /></label>
                  <label className="training-checkbox-field"><input type="checkbox"
                    checked={Boolean(configDraft.ltxValidation?.generateAudio)}
                    onChange={(event) => updateLtxValidation("generateAudio", event.target.checked)} />Generate validation audio</label>
                </div>
              </GeneratedOptionDisclosure>
            </section>
          ) : null}

          {targetLicense ? (
            <div className="model-gated-notice training-license-notice" role="note" aria-label="Base model licence">
              {targetLicense.notice ? <p className="model-license-terms">{targetLicense.notice}</p> : null}
              {safeExternalUrl(targetLicense.url) ? (
                <div className="model-gated-actions">
                  <a href={safeExternalUrl(targetLicense.url)} target="_blank" rel="noreferrer noopener">
                    Review license
                  </a>
                </div>
              ) : null}
              <label className="model-license-ack">
                <input
                  checked={licenseAcknowledged}
                  onChange={(event) => onLicenseAcknowledgedChange?.(event.target.checked)}
                  type="checkbox"
                />
                <span>Accept {targetLicense.name}; adapters inherit it.</span>
              </label>
            </div>
          ) : null}

          {isControlTarget ? (
            <p className="training-control-note inline-success">
              <strong>ControlNet training.</strong> A {controlType} condition is rendered from each image
              in the selected dataset — your data source — then a control branch is trained for{" "}
              {selectedTarget.ui?.label ?? selectedTarget.name} (applied at generation time). Use a
              captioned dataset; bring-your-own prepared/annotated datasets are coming next.
            </p>
          ) : null}

          {/* The condition above is rendered by a preprocessor, and a pose one needs DWPose. Offer
              it here rather than letting the queued run fail at the worker with an install error
              the Training Studio gives no way to act on. */}
          <RequiredModelsNotice
            detail="Preprocessing runs locally on the native worker, so the run would fail without it."
            downloadJobs={controlModelDownloadJobs}
            feature={`${controlType.charAt(0).toUpperCase()}${controlType.slice(1)} ControlNet training`}
            models={missingControlModels}
            onCancelJob={onCancelJob}
            onDownload={onDownloadModel}
            onOpenModels={onOpenModels}
            onOpenQueue={onOpenQueue}
          />

          <RequiredModelsNotice
            detail="It is applied to the base only while training, so your LoRA learns the subject instead of fighting the distillation; the run would fail without it."
            downloadJobs={controlModelDownloadJobs}
            feature={trainingAdapter?.feature ?? "LoRA training"}
            models={missingTrainingAdapterModels}
            onCancelJob={onCancelJob}
            onDownload={onDownloadModel}
            onOpenModels={onOpenModels}
            onOpenQueue={onOpenQueue}
          />

          <RequiredModelsNotice
            detail="Images without a subject mask get one generated with it when training starts; the run would be refused without it."
            downloadJobs={controlModelDownloadJobs}
            feature="Subject-masked training"
            models={missingSubjectSegmenterModels}
            onCancelJob={onCancelJob}
            onDownload={onDownloadModel}
            onOpenModels={onOpenModels}
            onOpenQueue={onOpenQueue}
          />

          <AdvancedSection
            hint="cleared values → preset default"
            onToggle={() => setShowAdvancedConfig(!showAdvancedConfig)}
            open={showAdvancedConfig}
          >
            <GeneratedOptionPanel
              className="training-advanced-grid"
              context={optionContext}
              items={[
                {
                  id: "training.requestedGpu",
                  skipPredicate: true,
                  binding: {
                    label: "Requested GPU",
                    onChange: (value) => updateConfigDraft("requestedGpu", value),
                    options: gpuOptions.map((gpu) => ({
                      value: gpu,
                      label: gpu === "auto" ? "Auto" : `GPU ${gpu}`,
                    })),
                    renderer: "select",
                    validationField: "requestedGpu",
                    value: configDraft.requestedGpu ?? "",
                  },
                },
                {
                  id: "training.config.rank",
                  visible: !(irisTask && isFullFinetune),
                  skipPredicate: true,
                  binding: {
                    label: "Rank",
                    onChange: (value) => updateConfigDraft("rank", value),
                    renderer: "number",
                    validationField: "rank",
                    value: configDraft.rank ?? "",
                  },
                },
                {
                  id: "training.config.alpha",
                  visible: !(irisTask && isFullFinetune),
                  skipPredicate: true,
                  binding: {
                    label: "Alpha",
                    min: isMossTrainingTarget ? "0" : undefined,
                    onChange: (value) => updateConfigDraft("alpha", value),
                    renderer: "number",
                    step: isMossTrainingTarget ? "any" : undefined,
                    validationField: "alpha",
                    value: configDraft.alpha ?? "",
                  },
                },
                {
                  key: "moss-seed",
                  visible: Boolean(isMossTrainingTarget),
                  render: () => (
                    <div className="form-row training-seed-control">
                      <label title="A literal nonnegative whole seed, including zero. Randomize chooses and saves a concrete value before submission.">
                        Seed
                        {numericInput("seed", { min: "0", step: "1", "aria-label": "MOSS training seed" }, true)}
                      </label>
                      <button
                        aria-label="Randomize seed"
                        className="secondary-action"
                        onClick={() => updateConfigDraft("seed", randomTrainingSeed())}
                        title="Randomize seed"
                        type="button"
                      >
                        <Icon.Refresh size={14} />
                      </button>
                    </div>
                  ),
                },
                /* Real hyperparameters the config validates (sc-10689). They live here
                   beside the other numeric knobs so every `> 0` error the rule set can
                   raise names an input the user can reach. The draft always seeds a
                   working value (configDraftFromTarget), so these are never empty. */
                {
                  id: "training.config.batchSize",
                  skipPredicate: true,
                  binding: {
                    label: "Batch size",
                    min: "1",
                    onChange: (value) => updateConfigDraft("batchSize", value),
                    renderer: "number",
                    tooltip: "Images per optimizer step. Higher batches smooth gradients but cost more VRAM.",
                    validationField: "batchSize",
                    value: configDraft.batchSize ?? "",
                  },
                },
                {
                  id: "training.config.gradientAccumulation",
                  skipPredicate: true,
                  binding: {
                    label: "Gradient accumulation",
                    min: "1",
                    onChange: (value) => updateConfigDraft("gradientAccumulation", value),
                    renderer: "number",
                    tooltip: "Micro-batches whose gradients are averaged into one optimizer update. Trains as if the batch were batch size × this value, without that batch's memory.",
                    validationField: "gradientAccumulation",
                    value: configDraft.gradientAccumulation ?? "",
                  },
                },
                {
                  id: "training.advanced.networkType",
                  visible: Boolean(showNetworkType),
                  skipPredicate: true,
                  binding: {
                    label: "Network type",
                    onChange: (value) => updateConfigDraft("networkType", value),
                    options: (networkTypeOptions ?? []).map((option) => {
                      const blocked = option === "lokr" && macLokrOnWanBlocked;
                      return {
                        disabled: blocked,
                        label: `${networkTypeLabel(option)}${blocked ? " — not on Mac for Wan targets" : ""}`,
                        value: option,
                      };
                    }),
                    renderer: "select",
                    tooltip: "What the run trains. LoRA is the standard low-rank adapter; LoKr (LyCORIS Kronecker) trains a much smaller, often more expressive adapter on targets that advertise it; Full base fine-tune updates every base weight and writes a fine-tuned checkpoint instead of an adapter — far more memory, offered only where the engine supports it.",
                    validationField: "networkType",
                    value: configDraft.networkType ?? "lora",
                  },
                },
                {
                  id: "training.advanced.baseTier",
                  visible: baseTierOptions.length > 0,
                  skipPredicate: true,
                  binding: {
                    label: "Base tier",
                    onChange: (value) => updateConfigDraft("baseTier", value),
                    options: baseTierOptions.map((option) => ({
                      value: option,
                      label: baseTierLabel(option),
                    })),
                    renderer: "select",
                    tooltip: "The base-model tier this run trains over, frozen. Auto picks the densest installed tier; a packed Q8/Q4 tier fits in less memory. An explicit tier must be installed — it is never swapped for another.",
                    validationField: "baseTier",
                    value: configDraft.baseTier || "auto",
                  },
                },
                {
                  id: "training.advanced.decomposeFactor",
                  visible: Boolean(showNetworkType && isLokrNetwork),
                  skipPredicate: true,
                  binding: {
                    label: "LoKr factor",
                    min: "-1",
                    onChange: (value) => updateConfigDraft("decomposeFactor", value),
                    renderer: "number",
                    step: "1",
                    tooltip: "How LoKr splits each layer size into two Kronecker factors. -1 picks the most balanced divisor pair (320 → 16 × 20); a positive value that divides the size uses blocks of that size, and otherwise caps the balanced split at that value.",
                    validationField: "decomposeFactor",
                    value: configDraft.decomposeFactor ?? "",
                  },
                },
                {
                  id: "training.advanced.loraTargetModules",
                  visible: Boolean(isMossTrainingTarget),
                  skipPredicate: true,
                  binding: {
                    ariaLabel: "MOSS target modules",
                    className: "training-sample-prompts",
                    hint: (
                      <span className="training-field-hint">
                        Exact case-sensitive native paths only (for example q, k, v, o, ffn_up_gate, ffn_down, or an exact dot path). Leave blank for all supported projections.
                      </span>
                    ),
                    inputProps: { rows: 4 },
                    label: "MOSS target modules",
                    onChange: (value) => updateConfigDraft("loraTargetModules", value),
                    placeholder: "q\nproj.q\nlayers.0.proj.q",
                    renderer: "textarea",
                    tooltip: "One native target path per line. Paths are case-sensitive and sent exactly as written; leave blank to train all supported MOSS projections.",
                    validationField: "loraTargetModules",
                    value: configDraft.loraTargetModules ?? "",
                  },
                },
                {
                  id: "training.config.optimizer",
                  skipPredicate: true,
                  binding: {
                    label: "Optimizer",
                    onChange: (value) => updateConfigDraft("optimizer", value),
                    options: visibleOptimizerOptions.map((optimizer) => ({
                      value: optimizer,
                      label: optimizerLabel(optimizer),
                    })),
                    renderer: "select",
                    validationField: "optimizer",
                    value: configDraft.optimizer ?? "",
                  },
                },
                {
                  id: "training.advanced.optimizerDCoef",
                  visible: isProdigyOptimizer(configDraft.optimizer),
                  skipPredicate: true,
                  binding: {
                    label: "Prodigy d_coef",
                    min: "0",
                    onChange: (value) => updateConfigDraft("optimizerDCoef", value),
                    placeholder: "1 (trainer default)",
                    renderer: "number",
                    step: "0.1",
                    tooltip: "Scales the step size Prodigy estimates from the run: below 1 trains more cautiously, above 1 more aggressively. Empty uses 1.",
                    validationField: "optimizerDCoef",
                    value: configDraft.optimizerDCoef ?? "",
                  },
                },
                {
                  id: "training.config.learningRate",
                  skipPredicate: true,
                  binding: {
                    label: "Learning rate",
                    onChange: (value) => updateConfigDraft("learningRate", value),
                    renderer: "number",
                    step: "0.00001",
                    validationField: "learningRate",
                    value: configDraft.learningRate ?? "",
                  },
                },
                {
                  id: "training.advanced.weightDecay",
                  skipPredicate: true,
                  binding: {
                    label: "Weight decay",
                    onChange: (value) => updateConfigDraft("weightDecay", value),
                    renderer: "number",
                    step: "0.00001",
                    validationField: "weightDecay",
                    value: configDraft.weightDecay ?? "",
                  },
                },
                {
                  id: "training.advanced.lrScheduler",
                  skipPredicate: true,
                  binding: {
                    label: "LR scheduler",
                    onChange: (value) => updateConfigDraft("lrScheduler", value),
                    options: visibleLrSchedulerOptions.map((option) => ({
                      value: option,
                      label: optionLabel(option),
                    })),
                    renderer: "select",
                    tooltip: "Learning-rate scheduler (not the timestep/noise scheduler). Constant holds the LR fixed for the whole run; linear and cosine decay it toward zero over the run.",
                    validationField: "lrScheduler",
                    value: configDraft.lrScheduler ?? "",
                  },
                },
                {
                  id: "training.advanced.lrWarmupSteps",
                  skipPredicate: true,
                  binding: {
                    label: "LR warmup steps",
                    min: "0",
                    onChange: (value) => updateConfigDraft("lrWarmupSteps", value),
                    renderer: "number",
                    tooltip: "Optional linear warmup: number of steps to ramp the LR up from zero before the scheduler body runs. 0 disables warmup.",
                    validationField: "lrWarmupSteps",
                    value: configDraft.lrWarmupSteps ?? "",
                  },
                },
                {
                  key: "weight-noise",
                  visible: Boolean(weightNoiseInputVisible),
                  render: () => (
                    <DraftNumber
                      draft={draft}
                      field="weightNoiseSigma"
                      label="Weight noise sigma"
                      max={weightNoiseSigmaMax}
                      step="0.0025"
                      title="Weight noise strength (sigma): after every optimizer step each adapter weight gets Gaussian noise scaled by sigma times that tensor's RMS. 0.0125 is the suggested strength."
                    />
                  ),
                },
                {
                  key: "gradient-noise",
                  visible: Boolean(gradientNoiseInputVisible),
                  render: () => (
                    <>
                      <DraftNumber
                        draft={draft}
                        field="gradientNoiseEta"
                        label="Gradient noise eta"
                        max={gradientNoiseEtaMax}
                        step="0.001"
                        title="Gradient noise initial scale (eta): every optimizer step adds Gaussian noise of standard deviation eta / (1 + step)^gamma to each adapter gradient, after clipping. 0.01 is the suggested scale."
                      />
                      <DraftNumber
                        draft={draft}
                        field="gradientNoiseGamma"
                        label="Gradient noise gamma"
                        max={gradientNoiseGammaMax}
                        step="0.05"
                        title="Gradient noise annealing exponent (gamma): larger values fade the noise out faster over the run. 0.55 is the default."
                      />
                    </>
                  ),
                },
                {
                  key: "aux-losses",
                  render: () =>
                    auxLosses
                      .filter((loss) => loss.on)
                      .map((loss) => <AuxLossKnobs draft={draft} key={loss.prefix} loss={loss} />),
                },
                {
                  id: "training.advanced.timestepType",
                  visible: !irisTask,
                  skipPredicate: true,
                  binding: {
                    label: "Timestep type",
                    onChange: (value) => updateConfigDraft("timestepType", value),
                    options: visibleTimestepTypeOptions.map((option) => ({
                      value: option,
                      label: optionLabel(option),
                    })),
                    renderer: "select",
                    validationField: "timestepType",
                    value: configDraft.timestepType ?? "",
                  },
                },
                {
                  id: "training.advanced.timestepBias",
                  visible: !irisTask,
                  skipPredicate: true,
                  binding: {
                    disabled: visibleTimestepBiasOptions.length < 2,
                    label: "Timestep bias",
                    onChange: (value) => updateConfigDraft("timestepBias", value),
                    options: visibleTimestepBiasOptions.map((option) => ({
                      value: option,
                      label: optionLabel(option),
                    })),
                    renderer: "select",
                    validationField: "timestepBias",
                    value: configDraft.timestepBias ?? "",
                  },
                },
                {
                  id: "training.advanced.lossType",
                  skipPredicate: true,
                  binding: {
                    disabled: visibleLossTypeOptions.length < 2,
                    label: "Loss type",
                    onChange: (value) => updateConfigDraft("lossType", value),
                    options: visibleLossTypeOptions.map((option) => ({
                      value: option,
                      label: option === "mse" ? "Mean Squared Error" : optionLabel(option),
                    })),
                    renderer: "select",
                    validationField: "lossType",
                    value: configDraft.lossType ?? "",
                  },
                },
                {
                  id: "training.advanced.trainingAdapterVersion",
                  visible: Boolean(showTrainingAdapter),
                  skipPredicate: true,
                  binding: {
                    disabled: visibleTrainingAdapterVersions.length < 2,
                    label: "De-distill adapter",
                    onChange: (value) => updateConfigDraft("trainingAdapterVersion", value),
                    options: visibleTrainingAdapterVersions.map((version) => ({
                      value: version,
                      label: trainingAdapter?.versions?.[version]?.label ?? version,
                    })),
                    renderer: "select",
                    tooltip: trainingAdapter?.title,
                    validationField: "trainingAdapterVersion",
                    value: configDraft.trainingAdapterVersion ?? "",
                  },
                },
                {
                  id: "training.config.resolution",
                  visible: !depthTask,
                  skipPredicate: true,
                  binding: {
                    label: "Resolution",
                    leadingOptions: visibleResolutionOptions.length ? null : (
                      <option value={configDraft.resolution ?? ""}>{configDraft.resolution ?? ""}</option>
                    ),
                    onChange: (value) => updateConfigDraft("resolution", value),
                    options: visibleResolutionOptions,
                    renderer: "select",
                    validationField: "resolution",
                    value: configDraft.resolution ?? "",
                  },
                },
                {
                  id: "training.advanced.mixedPrecision",
                  skipPredicate: true,
                  binding: {
                    disabled: Boolean(requiredFullPrecision),
                    hint: requiredFullPrecision ? (
                      <span className="training-field-hint">
                        This backend requires {requiredFullPrecision.toUpperCase()} for full base fine-tuning.
                      </span>
                    ) : null,
                    label: "Precision",
                    onChange: (value) => updateConfigDraft("precision", value),
                    options:
                      advertisedPrecisions && !requiredFullPrecision
                        ? advertisedPrecisions.map((option) => ({
                            value: option,
                            label: option.toUpperCase(),
                          }))
                        : undefined,
                    renderer: advertisedPrecisions && !requiredFullPrecision ? "select" : "text",
                    validationField: "precision",
                    value: requiredFullPrecision ?? configDraft.precision ?? "",
                  },
                },
                {
                  id: "training.advanced.sampleGuidanceScale",
                  visible: !irisTask,
                  skipPredicate: true,
                  binding: {
                    label: "Guidance scale",
                    onChange: (value) => updateConfigDraft("sampleGuidanceScale", value),
                    renderer: "number",
                    step: "0.1",
                    validationField: "sampleGuidanceScale",
                    value: configDraft.sampleGuidanceScale ?? "",
                  },
                },
              ]}
              registry={TRAINING_OPTION_REGISTRY}
              validationSummary={displayValidity}
            />

            {irisTask ? null : (
              <GeneratedOptionControl
                binding={{
                  className: "training-sample-prompts",
                  disabled: upstreamPrompts,
                  hint: (
                    <span className="training-field-hint">
                      {upstreamPrompts
                        ? "Iris' seven built-in validation prompts replace these."
                        : "One per line; previews capped by Sample count."}
                    </span>
                  ),
                  inputProps: { rows: 4 },
                  label: "Sample prompts",
                  onChange: (value) => updateConfigDraft("samplePrompts", value),
                  placeholder: "Blank uses trigger-phrase defaults.",
                  renderer: "textarea",
                  validationField: "samplePrompts",
                  value: configDraft.samplePrompts ?? "",
                }}
                ctx={optionContext}
                spec={TRAINING_OPTION_REGISTRY.require("training.advanced.samplePrompts")}
                validationSummary={displayValidity}
              />
            )}

            <div className="training-advanced-toggles">
              {isMossTrainingTarget ? (
                <>
                  <TechniqueToggle
                    checked={configDraft.cacheLatents !== false}
                    field="cacheLatents"
                    label="Cache VAE latents"
                    onChange={(event) => updateConfigDraft("cacheLatents", event.target.checked)}
                    title="Reuse frozen VAE latents, or turn off to encode each training image again every epoch. Caching keeps the encoded latents resident for the run (more memory); recomputing trades that residency for encode time."
                  />
                  <TechniqueToggle
                    checked={configDraft.cacheTextEmbeddings !== false}
                    field="cacheTextEmbeddings"
                    label="Cache text embeddings"
                    onChange={(event) => updateConfigDraft("cacheTextEmbeddings", event.target.checked)}
                    title="Reuse frozen text embeddings, or turn off to encode each caption again every epoch. Caching keeps the frozen text encoder's embeddings resident (more memory); recomputing trades that residency for encode time."
                  />
                </>
              ) : null}
              {checkpointingUnsupported && checkpointingLanes ? (
                <p className="training-field-hint" aria-label="Gradient checkpointing availability">
                  Gradient checkpointing for this target is implemented on{" "}
                  {checkpointingLanes.map((lane) => laneNames[lane] ?? lane).join(" and ") || "no backend yet"}, not on this
                  machine&apos;s backend, so it is not applied here. Lower the training size if the run does not fit.
                </p>
              ) : checkpointingUnsupported ? (
                <p className="training-field-hint">
                  This target&apos;s trainer does not implement gradient checkpointing, so it is not applied. Lower the
                  training resolution if the run does not fit.
                </p>
              ) : fullCheckpointingUnsupported ? (
                <p className="training-field-hint">
                  Gradient checkpointing is not available for a full base fine-tune yet, so it is not applied to this
                  run. Lower the training resolution if the run does not fit.
                </p>
              ) : (
                <TechniqueToggle
                  checked={Boolean(configDraft.gradientCheckpointing)}
                  field="gradientCheckpointing"
                  label="Gradient checkpointing"
                  onChange={(event) => updateConfigDraft("gradientCheckpointing", event.target.checked)}
                />
              )}
              {weightNoiseSupported ? (
                <TechniqueToggle
                  checked={weightNoiseEnabled}
                  field="weightNoiseSigma"
                  label="Weight noise"
                  onChange={(event) =>
                    updateConfigDraft("weightNoiseSigma", event.target.checked ? String(weightNoiseSigmaSuggested) : "")
                  }
                  title="Perturb the adapter weights with small seeded noise after every optimizer step (relative to each tensor's RMS) — a regularizer against overfitting a small character dataset. Off by default."
                />
              ) : null}
              {gradientNoiseSupported ? (
                <TechniqueToggle
                  checked={gradientNoiseEnabled}
                  field="gradientNoiseEta"
                  label="Gradient noise"
                  onChange={(event) => {
                    updateConfigDraft("gradientNoiseEta", event.target.checked ? String(gradientNoiseEtaSuggested) : "");
                    updateConfigDraft("gradientNoiseGamma", event.target.checked ? String(gradientNoiseGammaDefault) : "");
                  }}
                  title="Seeded Gaussian adapter-gradient noise: eta / (1 + step)^gamma. Helps escape poor early minima. Off by default."
                />
              ) : null}
              {resolutionBucketsSupported || resolutionBuckets ? (
                <TechniqueToggle
                  checked={Boolean(resolutionBuckets)}
                  field="resolutionBuckets"
                  label="Multi-resolution buckets"
                  onChange={(event) =>
                    updateConfigDraft(
                      "resolutionBuckets",
                      event.target.checked ? seedResolutionBuckets(selectedTarget, configDraft.resolution) : null,
                    )
                  }
                  title="Train every image at several resolutions with square rows, or explicitly choose width × height rows to assign images by closest aspect. Each row has its own repeat count per epoch. Replaces the single Resolution above. Off by default."
                />
              ) : null}
              {auxLosses.map((loss) => (
                <TechniqueToggle
                  checked={loss.on}
                  field={`${loss.prefix}Weight`}
                  invalid={invalidProps(displayValidity, `${loss.prefix}Weight`)}
                  key={loss.prefix}
                  label={loss.toggleLabel}
                  onChange={(event) =>
                    updateConfigDraft(`${loss.prefix}Weight`, event.target.checked ? String(loss.suggested) : "")
                  }
                  title={loss.toggleTitle}
                />
              ))}
              {subjectMaskLossSupported ? (
                <TechniqueToggle
                  checked={subjectMaskLossEnabled}
                  field="subjectMaskLoss"
                  invalid={invalidProps(displayValidity, "subjectMaskLoss")}
                  label="Subject-masked loss"
                  onChange={(event) => updateConfigDraft("subjectMaskLoss", event.target.checked)}
                  title="Subject-focused loss uses a mask on every image; missing masks are generated with SAM3 at training start. On in Z-Image character presets, otherwise off."
                />
              ) : null}
            </div>

            {selectedTarget?.family === "flux3" ? (
              <GeneratedOptionControl
                binding={{
                  inputProps: { rows: 6, title: selectedTarget.ui.description },
                  label: "Source options (JSON)",
                  onChange: (value) => updateConfigDraft("flux3", value),
                  renderer: "textarea",
                  validationField: "flux3",
                  value: configDraft.flux3 ?? "{}",
                }}
                ctx={optionContext}
                spec={TRAINING_OPTION_REGISTRY.require("training.advanced.flux3")}
                validationSummary={displayValidity}
              />
            ) : null}
            {iris ? (
              <IrisTrainingOptions
                captionFieldOptions={irisContext.captionFieldOptions}
                configDraft={configDraft}
                configValidity={displayValidity}
                fullRuns={irisContext.fullRuns}
                previousRuns={irisContext.previousRuns}
                updateConfigDraft={updateConfigDraft}
              />
            ) : null}
            {iris ? (
              <IrisCurriculaOptions
                configDraft={configDraft}
                configValidity={displayValidity}
                onApplyPreset={irisContext.applyPreset}
                planCheck={irisContext.planCheck}
                presets={irisContext.presets}
                resumeMetrics={irisContext.resumeMetrics}
                updateConfigDraft={updateConfigDraft}
              />
            ) : null}
            {resolutionBuckets ? (
              <fieldset className="training-resolution-buckets" {...invalidProps(displayValidity, "resolutionBuckets")}>
                <legend>Resolution buckets</legend>
                <span className="training-field-hint">
                  Square rows train every image at each listed resolution. Width × height rows assign each image only to its closest-aspect bucket; equal-aspect ties use the first row, not every resolution. Repeats apply within the assigned bucket.
                </span>
                <button
                  className="secondary-action"
                  disabled={!isMossTrainingTarget && !rectangularBuckets}
                  title={!isMossTrainingTarget && !rectangularBuckets ? "Width × height buckets require a MOSS training target." : undefined}
                  onClick={() => updateConfigDraft("resolutionBuckets", resolutionBuckets.map((row) => {
                    const edge = row.resolution ?? row.width ?? row.height ?? configDraft.resolution ?? "";
                    return rectangularBuckets
                      ? { resolution: edge, repeats: row.repeats }
                      : { width: edge, height: edge, repeats: row.repeats };
                  }))}
                  type="button"
                >
                  {rectangularBuckets ? "Use square buckets" : "Use width × height buckets"}
                </button>
                {resolutionBuckets.map((row, index) => (
                  <div className="training-resolution-bucket-row" key={index}>
                    {rectangularBuckets ? (
                      <div>
                        {["width", "height"].map((dimension) => (
                          <label key={dimension}>
                            {dimension === "width" ? "Width" : "Height"}
                            <input
                              aria-label={`Bucket ${index + 1} ${dimension}`}
                              inputMode="numeric"
                              onChange={(event) => updateResolutionBucket(index, dimension, event.target.value)}
                              type="text"
                              value={row[dimension] ?? ""}
                            />
                          </label>
                        ))}
                      </div>
                    ) : (
                      <label>
                        Resolution
                        {bucketResolutionOptions.length ? (
                          <select
                            aria-label={`Bucket ${index + 1} resolution`}
                            onChange={(event) => updateResolutionBucket(index, "resolution", event.target.value)}
                            value={row.resolution ?? ""}
                          >
                            {bucketResolutionOptions.map(String).includes(String(row.resolution)) ? null : (
                              <option value={row.resolution ?? ""}>{row.resolution ?? ""}</option>
                            )}
                            {bucketResolutionOptions.map((resolution) => (
                              <option key={resolution} value={resolution}>{resolution}</option>
                            ))}
                          </select>
                        ) : (
                          <input
                            aria-label={`Bucket ${index + 1} resolution`}
                            min={resolutionBucketStride}
                            onChange={(event) => updateResolutionBucket(index, "resolution", event.target.value)}
                            step={resolutionBucketStride}
                            type="number"
                            value={row.resolution ?? ""}
                          />
                        )}
                      </label>
                    )}
                    <label>
                      Repeats
                      <input
                        aria-label={`Bucket ${index + 1} repeats`}
                        max={resolutionBucketRepeatsMax}
                        min="1"
                        onChange={(event) => updateResolutionBucket(index, "repeats", event.target.value)}
                        step="1"
                        type="number"
                        value={row.repeats ?? ""}
                      />
                    </label>
                    <button
                      aria-label={`Remove bucket ${index + 1}`}
                      className="secondary-action"
                      onClick={() =>
                        updateConfigDraft(
                          "resolutionBuckets",
                          resolutionBuckets.filter((_, rowIndex) => rowIndex !== index),
                        )
                      }
                      type="button"
                    >
                      Remove
                    </button>
                  </div>
                ))}
                <button
                  className="secondary-action"
                  disabled={resolutionBuckets.length >= resolutionBucketsMax}
                  onClick={() =>
                    updateConfigDraft("resolutionBuckets", [
                      ...resolutionBuckets,
                      rectangularBuckets
                        ? {
                            width: String(configDraft.resolution ?? ""),
                            height: String(configDraft.resolution ?? ""),
                            repeats: "1",
                          }
                        : { resolution: String(configDraft.resolution ?? ""), repeats: "1" },
                    ])
                  }
                  type="button"
                >
                  Add bucket
                </button>
              </fieldset>
            ) : null}
            {subjectMaskLossEnabled ? (
              <div className="training-subject-mask-loss">
                <DraftNumber
                  draft={draft}
                  field="subjectMaskBackgroundWeight"
                  label="Background weight"
                  max={subjectMaskWeightMax}
                  step="0.05"
                  title="Loss weight of background pixels (outside the subject mask). 0 ignores the background entirely. The loss is still averaged over the whole image, so with a low background weight and a small subject the effective learning rate drops roughly in proportion to the subject's share of the frame."
                />
                <DraftNumber
                  draft={draft}
                  field="subjectMaskSubjectWeight"
                  label="Subject weight"
                  max={subjectMaskWeightMax}
                  step="0.05"
                  title="Loss weight of subject pixels (inside the subject mask). Must be greater than 0."
                />
                {subjectMaskCoverageAffordance}
              </div>
            ) : null}
          </AdvancedSection>

          {/* Dataset Doctor readout before the Train button (sc-6534). Advisory: it
              only hard-blocks training when the gate is Blocked (too few images / a
              fatal flag); warnings stay informational. A Blocked gate now rides in the
              chip row below as one of configValidity's errors (sc-10648), so the
              hand-rolled "isn't ready to train" paragraph is gone. */}
          <DatasetDoctorReadout {...datasetDoctor} compact />

          {/* Iris data-walk preflight (sc-25685): upstream's ranged sampler only visits whole
              640-item chunks, so part of a dataset can go unused. Non-blocking — the run is
              valid, the user should just know before launching. */}
          {iris && irisContext.dataWalk?.warning ? (
            <p className="inline-warning" role="status">{irisContext.dataWalk.warning}</p>
          ) : null}

          {/* Only broken values, never the "you haven't picked a dataset yet" hints —
              those are obvious from the form. Sits against the actions row so it reads
              as the reason Start training is dead (sc-10501). */}
          {portableFeedbackStatus(trainingFeedback) ? <p role="status">{portableFeedbackStatus(trainingFeedback)}</p> : null}
          <ValidationSummary issues={displayValidity.surfaced} label="Configuration errors" />

          <div className="training-config-actions">
            <button className="secondary-action" onClick={resetConfigDefaults} type="button">
              Reset defaults
            </button>
            <button
              className="primary-action"
              disabled={!displayValidity.ready || submittingJob || portableFeedbackBlocks(trainingFeedback)}
              onClick={() => { if (!portableFeedbackBlocks(trainingFeedback)) submitTrainingJob(); }}
              type="button"
            >
              {submittingJob ? "Queuing" : "Start training"}
            </button>
          </div>
          {configSnapshot ? <pre className="training-config-snapshot">{JSON.stringify(configSnapshot, null, 2)}</pre> : null}
        </div>
      )}
    </WorkPanel>
  );
}
