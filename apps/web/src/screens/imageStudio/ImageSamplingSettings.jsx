import { mossDmd2, mossFourStep, mossLegacyDmd, mossEightStep, mossFlowSampling, mossEightStepAcceleration } from "../../mossImage.js";
import { MOSS_DMD2_SHIFT, mossAccelerationDeclared } from "../../mossImageStudio.js";
import React from "react";
import { StudioSettingsGroup } from "../../components/StudioSettingsTabs.jsx";
import { minStepsForModel } from "../../modelLimits.js";
import { CAPTION_OVERFLOW_LABELS } from "./samplingControls.js";
import { GUIDANCE_METHOD_LABELS, SAMPLER_LABELS, SCHEDULER_LABELS, fixedStepsForModel, maxStepsForModel, stepsDefaultFromModel } from "../../samplerOptions.js";
import { InfoTip } from "../../components/InfoTip.jsx";
import { GeneratedOptionPanel } from "../../optionPanels/GeneratedOptionPanel.jsx";
import { IMAGE_OPTION_REGISTRY } from "../../optionPanels/imageSchema.js";
import { buildOptionContext } from "../../optionPanels/predicates.js";
import { IMAGE_CUSTOM_RENDERERS } from "./imageOptionRenderers.jsx";

// In DMD2 mode "default" is the schedule the LoRA was distilled on.
const MOSS_DMD2_SCHEDULER_LABELS = { ...SCHEDULER_LABELS, default: "DMD2 schedule (recommended)" };
// In 8-step mode "default" is the distillation's original data-space sampler, not the model default.
const MOSS_EIGHT_STEP_SAMPLER_LABELS = { ...SAMPLER_LABELS, default: "Original 8-step · up to 2 MP" };

// Settings tab › Sampling: the denoise knobs every model shares (cleared values → model
// default), then "For this model" — the blocks only one model family declares (MOSS-Image, PAG,
// MiniMax-H3-Image's sampler, Krea 2's multi-phase denoise). Each keeps the availability
// condition it had in Advanced; the group heading drops out when none apply.
export function ImageSamplingSettings({
  datasetBatchMode = false,
  mossEdit,
  mossImageAdvanced,
  setSeed,
  seed,
  dimensionConstraints,
  setReferenceDimensionIntent,
  setWidthOverride,
  activeDimensionIntent,
  dropdownWidth,
  widthOverride,
  setHeightOverride,
  dropdownHeight,
  heightOverride,
  moss,
  mossDmd,
  mossImage = {},
  setMossField,
  setSampler,
  sampler,
  samplerOptions,
  setScheduler,
  scheduler,
  schedulerOptions,
  showSchedulerShift,
  setSchedulerShift,
  effectiveSchedulerShift,
  selectedModel,
  setMossDmdSteps,
  setStepsOverride,
  mossDmdSteps,
  mossAccelGuidance = "",
  setMossAccelGuidance,
  mossAccelShift = null,
  setMossAccelShift,
  stepsOverride,
  supportsGuidance,
  setGuidanceOverride,
  guidanceOverride,
  samplingGuidanceDefault,
  supportsCfgInterval,
  cfgIntervalDisabled,
  setCfgInterval,
  cfgInterval,
  cfgIntervalError,
  captionOverflowChoices,
  setCaptionOverflow,
  outgoingCaptionOverflow,
  showH3ImageSampler,
  h3ImageSampler,
  setH3ImageSampler,
  h3ImageSamplerError,
  pagCapability,
  pag,
  setPag,
  pagError,
  showLowResStart,
  lowResStart,
  setLowResStart,
  lowResStartResolved,
  showChainedDenoisePasses,
  chainedDenoisePasses,
  setChainedDenoisePasses,
  chainedDenoisePassesResolved,
  stepCache,
  setStepCache,
  stepCacheError,
  supportsTextStyle,
  textStyleGainConfig,
  setTextStyleGain,
  textStyleGain,
  showGuidanceMethodPicker,
  setGuidanceMethod,
  guidanceMethod,
  guidanceMethodOptions,
  showCfgNegativePrompt,
  setNegativePrompt,
  negativePrompt,
  showNag,
  nag,
  setNag,
  nagCapability = null,
  nagSupported = true,
  // Krea 2 multi-phase denoise (epic 13879 S5, sc-13885).
  multiPhaseAvailable,
  multiPhaseEnabled,
  applyTurboFinishPreset,
  setMultiPhasePhases,
  setMultiPhaseEnabled,
  multiPhasePhases,
  selectedLoras,
  validationSummary,
}) {
  const legacyEight = mossDmd && mossLegacyDmd(mossImage);
  const eightStep = mossDmd && mossEightStep(mossImage);
  const fourStep = mossDmd && mossFourStep(mossImage);
  const dmd2 = mossDmd && mossDmd2(mossImage);
  const flowTurbo = mossDmd && mossFlowSampling(mossImage);
  // Only DMD's fixed step codes leave nothing to adjust: no CFG branch, schedule or shift. The 4-step,
  // 8-step and DMD2 LoRAs run the ordinary flow sampler, so every control stays live; their published
  // CFG 1 and shift are the defaults, never a limit.
  const fixedCodes = mossDmd && !flowTurbo;
  const accelShiftDefault = dmd2 ? MOSS_DMD2_SHIFT : 5;
  // Leaving DMD's data-space sampler lands on the model's declared schedule, not a hard-coded one.
  const declaredScheduler = selectedModel?.defaults?.scheduler;
  const flowSchedulerDefault = declaredScheduler && declaredScheduler !== "default" ? declaredScheduler : "simple";
  const selectSampler = (value) => {
    if (eightStep) {
      if (value === "default") { setMossField("acceleration", mossEightStepAcceleration(mossImage, false)); return; }
      if (legacyEight) setScheduler(flowSchedulerDefault);
      setMossField("acceleration", mossEightStepAcceleration(mossImage, true));
    }
    setSampler(value);
  };
  const selectScheduler = (value) => {
    if (eightStep) {
      if (legacyEight && value === "default") return;
      if (legacyEight) setSampler("euler");
      setMossField("acceleration", mossEightStepAcceleration(mossImage, true));
    }
    setScheduler(eightStep && value === "default" ? flowSchedulerDefault : value);
  };
  // Only the precisions the checkpoint declares a package for; one left means there is nothing to choose.
  const precisionChoices = (choices) => choices.filter(({ value }) => mossAccelerationDeclared(selectedModel, value));
  const fourStepPrecision = precisionChoices([
    { value: "turbo4_bf16", label: "Standard precision · less memory" },
    { value: "turbo4_fp32", label: "Full precision · more memory" },
  ]);
  const eightStepPrecision = precisionChoices([
    { value: legacyEight ? "unmerged_bf16" : "turbo8_bf16", label: "Standard precision · less memory" },
    { value: legacyEight ? "full_fp32" : "turbo8_fp32", label: "Full precision · more memory" },
  ]);
  const modelSpecific = Boolean(moss || showH3ImageSampler || pagCapability || multiPhaseAvailable);
  const optionContext = buildOptionContext({
    operation: mossEdit ? "edit_image" : "text_to_image",
    model: selectedModel ?? { type: "image" },
  });

  const resolvedSamplerOptions = eightStep
    ? [...samplerOptions.filter((value) => value !== "default"), "default"]
    : samplerOptions;
  const resolvedSchedulerOptions = eightStep
    ? ["default", ...schedulerOptions.filter((value) => value !== "default")]
    : schedulerOptions;

  const modelSpecificItems = [
    {
      key: "moss-accel-4step",
      id: "advanced.mossImage.acceleration",
      visible: Boolean(moss && fourStep && fourStepPrecision.length > 1),
      binding: {
        label: "Acceleration precision",
        value: mossImage.acceleration,
        onChange: (value) => setMossField("acceleration", value),
        options: fourStepPrecision,
      },
    },
    {
      key: "moss-accel-8step",
      id: "advanced.mossImage.acceleration",
      visible: Boolean(moss && eightStep && eightStepPrecision.length > 1),
      binding: {
        label: "Acceleration precision",
        value: mossImage.acceleration,
        onChange: (value) => setMossField("acceleration", value),
        options: eightStepPrecision,
      },
    },
    {
      id: "advanced.mossImage.max_sequence_length",
      visible: Boolean(moss),
      binding: {
        value: mossImage.max_sequence_length ?? 4096,
        parse: Number,
        onChange: (value) => setMossField("max_sequence_length", value),
      },
    },
    {
      id: "advanced.mossImage.training_shift",
      visible: Boolean(moss && mossEdit),
      binding: {
        value: mossImage.training_shift ?? 1,
        parse: Number,
        onChange: (value) => setMossField("training_shift", value),
      },
    },
    {
      id: "advanced.mossImage.uncond_skip_layers",
      visible: Boolean(moss && !mossEdit),
      binding: {
        value: mossImage,
        disabled: Boolean(fixedCodes),
        onChange: setMossField,
        uncondPlaceholder: flowTurbo ? "[] (accelerated default); [22] skips" : undefined,
      },
    },
    /* SW-7106: MiniMax-H3-Image's sampler. Euler is the released deterministic step;
       LCM re-noises each step's clean estimate with a noise scale ramping from start
       to end, optionally clipped. Shown only for a model that declares it. */
    {
      id: "advanced.h3ImageSampler",
      visible: Boolean(showH3ImageSampler),
      binding: {
        value: h3ImageSampler,
        onChange: setH3ImageSampler,
        error: h3ImageSamplerError,
      },
    },
    {
      id: "advanced.pag",
      visible: Boolean(pagCapability),
      binding: {
        value: pag,
        onChange: setPag,
        capability: pagCapability,
        error: pagError,
      },
    },
    /* Krea 2 multi-phase denoise (epic 13879 S5, sc-13885). EXPERIMENTAL, shown only for
       a model whose `loraCompatibility.types` declares "acceleration" in text-to-image
       mode — matching the worker gate. The phase editor references the LoRAs picked in the
       LoRAs tab by index. */
    {
      id: "advanced.phases",
      visible: Boolean(multiPhaseAvailable),
      binding: {
        enabled: multiPhaseEnabled,
        onApplyTurboFinish: applyTurboFinishPreset,
        onChange: setMultiPhasePhases,
        onToggleEnabled: setMultiPhaseEnabled,
        phases: multiPhasePhases,
        selectedLoras,
      },
    },
  ];

  const items = [
    {
      id: "image.seed",
      skipPredicate: true,
      binding: {
        value: seed,
        onChange: setSeed,
        disabled: mossEdit && Boolean(mossImageAdvanced.noise),
        placeholder: mossEdit && mossImageAdvanced.noise ? "Supplied noise (seed null)" : "Random",
      },
    },
    /* SW-7100: a model with exactly one legal step count (hardMinSteps === hardMaxSteps)
       has no Steps control; the job leaves steps to the model default. */
    {
      id: "advanced.steps",
      skipPredicate: true,
      visible: mossDmd || fixedStepsForModel(selectedModel) == null,
      binding: {
        value: mossDmd ? mossDmdSteps : stepsOverride,
        onChange: (value) => (mossDmd ? setMossDmdSteps(value) : setStepsOverride(value)),
        min: String(mossDmd ? 1 : minStepsForModel(selectedModel)),
        // DMD was trained on step codes 1 to 8 and has no others; the flow LoRAs take any count.
        max: fixedCodes ? "8" : moss ? undefined : String(maxStepsForModel(selectedModel)),
        placeholder: String(mossDmd ? (fourStep ? 4 : 8) : (stepsDefaultFromModel(selectedModel) ?? "")),
        after: (
          <>
            {fourStep ? <p className="field-hint">Use 4 steps around 1MP, 6 around 1536 wide, or 8 at 2048 square.</p> : null}
            {legacyEight ? <p className="field-hint">Above about 2 MP the original sampler can repeat heads or text. Use Euler for larger images.</p> : null}
          </>
        ),
      },
    },
    {
      id: "advanced.guidanceScale",
      visible: Boolean(supportsGuidance),
      skipPredicate: true,
      binding: {
        disabled: Boolean(fixedCodes),
        value: flowTurbo ? mossAccelGuidance : guidanceOverride,
        onChange: flowTurbo ? setMossAccelGuidance : setGuidanceOverride,
        placeholder: samplingGuidanceDefault == null ? "" : String(samplingGuidanceDefault),
        after: supportsGuidance && moss && !fixedCodes && (flowTurbo ? mossAccelGuidance : guidanceOverride) !== "" && Number(flowTurbo ? mossAccelGuidance : guidanceOverride) === 0 ? (
          <p className="field-hint">Guidance 0 ignores the prompt and follows only the negative prompt. Use 1 to turn guidance off, or clear it for the default ({samplingGuidanceDefault}).</p>
        ) : null,
      },
    },
    {
      id: "advanced.schedulerShift",
      visible: Boolean(showSchedulerShift),
      skipPredicate: true,
      binding: {
        disabled: fixedCodes || selectedModel?.image?.supportsSchedulerShift === false,
        inputTitle: selectedModel?.image?.supportsSchedulerShift === false ? "This model has no native flow schedule shift." : undefined,
        value: flowTurbo ? mossAccelShift ?? "" : effectiveSchedulerShift,
        onChange: flowTurbo ? (value) => setMossAccelShift(value === "" ? null : value) : setSchedulerShift,
        placeholder: flowTurbo ? String(accelShiftDefault) : selectedModel?.defaults?.schedulerShift == null ? "Model default" : String(selectedModel.defaults.schedulerShift),
      },
    },
    {
      id: "advanced.sampler",
      visible: resolvedSamplerOptions.length > 0,
      skipPredicate: true,
      binding: {
        value: mossEdit ? "euler" : legacyEight ? "default" : sampler,
        onChange: selectSampler,
        disabled: Boolean(mossEdit),
        options: resolvedSamplerOptions,
        optionLabels: eightStep ? MOSS_EIGHT_STEP_SAMPLER_LABELS : SAMPLER_LABELS,
      },
    },
    {
      id: "advanced.scheduler",
      visible: resolvedSchedulerOptions.length > 0,
      skipPredicate: true,
      binding: {
        value: mossEdit ? "moss_training_grid" : legacyEight ? "default" : scheduler,
        onChange: selectScheduler,
        disabled: Boolean(mossEdit),
        options: resolvedSchedulerOptions,
        optionLabels: dmd2 ? MOSS_DMD2_SCHEDULER_LABELS : SCHEDULER_LABELS,
      },
    },
    {
      id: "image.width",
      visible: !datasetBatchMode,
      skipPredicate: true,
      binding: {
        min: dimensionConstraints.min,
        max: dimensionConstraints.max,
        step: dimensionConstraints.step,
        placeholder: activeDimensionIntent?.width === null ? "Auto (reference canvas)" : String(dropdownWidth),
        value: widthOverride,
        onChange: (value) => {
          setReferenceDimensionIntent(null);
          setWidthOverride(value);
        },
      },
    },
    {
      id: "image.height",
      visible: !datasetBatchMode,
      skipPredicate: true,
      binding: {
        min: dimensionConstraints.min,
        max: dimensionConstraints.max,
        step: dimensionConstraints.step,
        placeholder: activeDimensionIntent?.height === null ? "Auto (reference canvas)" : String(dropdownHeight),
        value: heightOverride,
        onChange: (value) => {
          setReferenceDimensionIntent(null);
          setHeightOverride(value);
        },
      },
    },
    /* sc-25681: the CFG interval — guidance runs only at model times inside
       [start, end] (1 = noise, 0 = clean). Disabled, and not sent, while guidance is
       1.0: the engine refuses an interval there because it would do nothing. */
    {
      id: "advanced.cfgInterval",
      visible: Boolean(supportsCfgInterval),
      binding: {
        disabled: cfgIntervalDisabled,
        value: cfgInterval,
        onChange: setCfgInterval,
        error: cfgIntervalError,
      },
    },
    {
      id: "advanced.guidanceMethod",
      visible: Boolean(showGuidanceMethodPicker),
      skipPredicate: true,
      binding: {
        value: guidanceMethod,
        onChange: setGuidanceMethod,
        options: guidanceMethodOptions,
        optionLabels: GUIDANCE_METHOD_LABELS,
        labelNode: (
          <span className="field-label">
            Guidance method
            {guidanceMethod === "cfg_pp" ? (
              <InfoTip help="image-model-settings#guidance-method" label="About CFG++" tone="warn">
                CFG++ reparameterizes guidance — use a low CFG (~1.5–2.5); high values over-saturate.
              </InfoTip>
            ) : null}
          </span>
        ),
      },
    },
    {
      id: "advanced.captionOverflow",
      visible: captionOverflowChoices.length > 0,
      binding: {
        ariaLabel: "Caption overflow",
        value: outgoingCaptionOverflow,
        onChange: setCaptionOverflow,
        options: ["default", ...captionOverflowChoices],
        optionLabels: CAPTION_OVERFLOW_LABELS,
      },
    },
    {
      id: "advanced.textStyleGain",
      visible: Boolean(supportsTextStyle),
      binding: {
        className: "text-style-gain",
        label: textStyleGainConfig?.label ?? "Text style",
        min: textStyleGainConfig?.min ?? 0.25,
        max: textStyleGainConfig?.max ?? 1.75,
        step: textStyleGainConfig?.step ?? 0.05,
        value: textStyleGain,
        parse: Number,
        onChange: setTextStyleGain,
        valueDisplay: Number(textStyleGain).toFixed(2),
      },
    },
    {
      id: "advanced.lowResStart",
      visible: Boolean(showLowResStart),
      binding: {
        value: lowResStart,
        onChange: setLowResStart,
        resolved: lowResStartResolved,
      },
    },
    {
      id: "advanced.chainedDenoisePasses",
      visible: Boolean(showChainedDenoisePasses),
      binding: {
        value: chainedDenoisePasses,
        onChange: setChainedDenoisePasses,
        resolved: chainedDenoisePassesResolved,
        samplerOptions,
        schedulerOptions,
      },
    },
    {
      id: "advanced.stepCache",
      binding: {
        value: stepCache,
        onChange: setStepCache,
        error: stepCacheError,
      },
    },
    {
      id: "image.negativePrompt",
      visible: Boolean(showCfgNegativePrompt),
      skipPredicate: true,
      binding: {
        className: "prompt-field span-full",
        disabled: Boolean(fixedCodes),
        value: negativePrompt,
        onChange: setNegativePrompt,
      },
    },
    {
      id: "advanced.nag",
      visible: Boolean(showNag),
      // Shown from the model's declared capability (`model.nag`); kept visible when restored/active
      // so the user can toggle NAG off. The control names why the current model or route cannot run it.
      skipPredicate: true,
      binding: {
        value: nag,
        onChange: setNag,
        capability: nagCapability,
        supported: nagSupported,
      },
    },
    {
      key: "for-this-model",
      visible: modelSpecific,
      render: () => (
        <StudioSettingsGroup label="For this model">
          <GeneratedOptionPanel
            as={React.Fragment}
            context={optionContext}
            customRenderers={IMAGE_CUSTOM_RENDERERS}
            items={modelSpecificItems}
            registry={IMAGE_OPTION_REGISTRY}
            validationSummary={validationSummary}
          />
        </StudioSettingsGroup>
      ),
    },
  ];

  return (
    <GeneratedOptionPanel
      className="studio-grid image-sampling-settings"
      context={optionContext}
      customRenderers={IMAGE_CUSTOM_RENDERERS}
      items={items}
      registry={IMAGE_OPTION_REGISTRY}
      validationSummary={validationSummary}
    />
  );
}
