import { sourcePrecisionLabel } from "../../quantTier.js";
import {
  humanizedNumberMenu,
  isLtx23PipelineModel,
  isLtx25VideoModel,
  LTX25_AUTO_DURATION_MIN_SECONDS,
  LTX25_AUTO_DURATION_MAX_SECONDS,
  clampLtx25AutoDurationSeconds,
  clampLtx25TemporalUpsampleRounds,
} from "./videoTierHelpers.js";
import { SamplerSchedulerFields, SamplingSeedField, SamplingStepsField } from "../../components/SamplerSchedulerFields.jsx";
import React from "react";
import { turboRecipeSummary } from "../../minimaxH3Turbo.js";
import { qualityChoices } from "../../jobTypes.js";
import { guidanceDefaultFromModel, stepsDefaultFromModel } from "../../samplerOptions.js";
import { StudioSettingsGroup } from "../../components/StudioSettingsTabs.jsx";
import { InfoTip } from "../../components/InfoTip.jsx";
import { GeneratedOptionPanel } from "../../optionPanels/GeneratedOptionPanel.jsx";
import { VIDEO_OPTION_REGISTRY } from "../../optionPanels/videoSchema.js";
import { buildOptionContext } from "../../optionPanels/predicates.js";
import { VIDEO_CUSTOM_RENDERERS } from "./videoOptionRenderers.jsx";

// Whether the "For this model" group under Sampling has anything to show — the model-specific
// blocks (Wan Lightning, MiniMax-H3 Turbo + Veda, LTX-2.3, LTX-2.5). The group is omitted when
// none apply.
export function videoModelSpecificSettingsApply({ showLightning, showTurbo, veda, selectedModel }) {
  return Boolean(showLightning || showTurbo || veda?.enabled || isLtx23PipelineModel(selectedModel) || isLtx25VideoModel(selectedModel));
}

// Settings tab › Sampling: the sampling overrides that lived in Advanced (seed, steps, guidance,
// sampler / scheduler / shift, negative prompt, clip strength, SVD quality, legacy LTX guidance),
// then the "For this model" group of engine-specific blocks. Cleared values → model default.
export function VideoSamplingSettings({
  showTurbo,
  veda,
  setVeda,
  vedaSteps,
  showLightning,
  lightning,
  setLightning,
  turboVariants,
  selectTurboVariant,
  activeTurboVariant,
  selectedModel,
  setLtxPipeline,
  ltxPipeline,
  setDistilledVariant,
  distilledVariant,
  setPrecision,
  precision,
  setTransformerVariant,
  transformerVariant,
  ltx25Dev,
  setVaeDecoder,
  vaeDecoder,
  autoDuration,
  setAutoDuration,
  setAutoDurationMinSeconds,
  setAutoDurationMaxSeconds,
  autoDurationMinSeconds,
  autoDurationMaxSeconds,
  setTemporalUpsampleRounds,
  temporalUpsampleRounds,
  showsLegacyLtxGuidanceControls,
  setLtxVideoCfg,
  ltxVideoCfg,
  setLtxVideoStg,
  ltxVideoStg,
  setLtxVideoRescale,
  ltxVideoRescale,
  showClipStrength,
  mode,
  setVideoConditioningStrength,
  videoConditioningStrength,
  setBridgeRightVideoConditioningStrength,
  bridgeRightVideoConditioningStrength,
  showQualitySegment,
  quality,
  setQuality,
  seed,
  setSeed,
  sampler,
  scheduler,
  samplerOptions,
  schedulerOptions,
  setSampler,
  setScheduler,
  setSchedulerShift,
  schedulerShift,
  stepsChoice,
  lightningActive,
  stepsOffMenu,
  stepsOverride,
  stepsPinned,
  setStepsOverride,
  minSteps,
  stepsPinnedValue,
  supportsGuidance,
  setGuidanceOverride,
  guidanceOverride,
  supportsNegativePrompt,
  setNegativePrompt,
  negativePrompt,
  validationSummary,
}) {
  const isLtx23 = isLtx23PipelineModel(selectedModel);
  const isLtx25 = isLtx25VideoModel(selectedModel);
  const modelSpecific = videoModelSpecificSettingsApply({ showLightning, showTurbo, veda, selectedModel });
  const optionContext = buildOptionContext({
    operation: mode,
    model: selectedModel ?? { type: "video" },
  });

  const modelSpecificItems = [
    {
      key: "lightning-wrap",
      visible: Boolean(showLightning),
      render: () => (
        <div className="lightning-toggle studio-field span-2">
          <GeneratedOptionPanel
            as={React.Fragment}
            context={optionContext}
            items={[
              {
                id: "advanced.lightning",
                skipPredicate: true,
                binding: {
                  className: "checkline",
                  value: lightning,
                  onChange: setLightning,
                  labelSuffix: (
                    <InfoTip help="video-model-settings#lightning-fast-4-step" label="About Lightning">
                      {lightning
                        ? "On: ~10× faster, 4 steps, CFG off, small quality trade-off. Steps and guidance are governed by the recipe."
                        : "Off: full multi-step quality with CFG (slower). Use the Steps and Guidance controls above."}
                    </InfoTip>
                  ),
                },
              },
            ]}
            registry={VIDEO_OPTION_REGISTRY}
            validationSummary={validationSummary}
          />
        </div>
      ),
    },
    /* MiniMax-H3 turbo (sc-18727). A VARIANT selector, not a toggle: the three published
       fl2v adapters carry three different (NFE, video shift) pairs, so "on" is not one
       state. Writes the SAME `selectedLoraIds` the LoRA picker writes — the control and
       the picker are two views of one selection, which is why they cannot disagree.
       Default-on (seeded once per model): sc-18729 measured 2.42 h against 12.6 min at
       the model's default canvas. */
    {
      key: "turbo-select",
      visible: Boolean(showTurbo),
      render: () => (
        <div className="lightning-toggle studio-field span-2">
          <label>
            <span className="field-label">
              Turbo (step-distilled)
              <InfoTip help="video-studio#for-this-model" label="About Turbo">
                {!turboVariants.length
                  ? "No turbo adapter installed for this model. Install one from the LoRA library to render in 4–8 steps instead of the full schedule."
                  : activeTurboVariant
                    ? `On: ${turboRecipeSummary(activeTurboVariant)}. Roughly 7–12× faster (measured 12.6 min against 2.42 h at 1344×768). The distilled checkpoints are trained at 544p/768p and upstream is still improving their detail, so this is a different sample rather than the same one faster — turn it off for the reference schedule.`
                    : "Off: the full schedule at the model's own sigma shift. Slow — a default-canvas clip measured 2.42 h."}
              </InfoTip>
            </span>
            <select
              aria-label="Turbo (step-distilled)"
              disabled={!turboVariants.length}
              onChange={(event) => selectTurboVariant(event.target.value)}
              value={activeTurboVariant?.id ?? ""}
            >
              <option value="">Off — {selectedModel?.defaults?.steps ?? 50} steps</option>
              {turboVariants.map((variant) => (
                <option key={variant.id} value={variant.id}>
                  {variant.name} — {variant.sampling.steps} steps
                </option>
              ))}
            </select>
          </label>
        </div>
      ),
    },
    {
      id: "advanced.veda",
      visible: Boolean(showTurbo || veda.enabled),
      skipPredicate: true,
      binding: {
        value: veda,
        onChange: setVeda,
        steps: vedaSteps,
      },
    },
    {
      id: "advanced.ltxPipeline",
      visible: isLtx23,
      skipPredicate: true,
      binding: {
        value: ltxPipeline,
        onChange: setLtxPipeline,
        options: [
          { value: "auto", label: "Auto (follow quality)" },
          { value: "distilled", label: "Distilled (single-stage)" },
          { value: "two_stage", label: "Two-stage (dev + upscaler)" },
        ],
      },
    },
    {
      id: "advanced.distilledVariant",
      visible: isLtx23,
      skipPredicate: true,
      binding: {
        value: distilledVariant,
        onChange: setDistilledVariant,
        options: [
          { value: "1.1", label: "1.1 (newer aesthetic + audio)" },
          { value: "1.0", label: "1.0 (original)" },
        ],
      },
    },
    {
      id: "advanced.precision",
      visible: isLtx23 && !sourcePrecisionLabel(selectedModel),
      skipPredicate: true,
      binding: {
        value: precision,
        onChange: setPrecision,
        options: [
          { value: "fp8", label: "FP8 (lower VRAM)" },
          { value: "bf16", label: "BF16 (higher quality, CPU offload)" },
        ],
      },
    },
    {
      id: "advanced.transformerVariant",
      visible: isLtx25,
      skipPredicate: true,
      binding: {
        ariaLabel: "LTX-2.5 transformer",
        labelNode: (
          <span className="field-label">
            Transformer
            <InfoTip help="video-model-settings#transformer" label="About Transformer">
              {ltx25Dev
                ? "Dev uses the guided 30-step transformer and the bundled stage-two distilled refinement."
                : "Distilled is the default packed transformer and does not apply the refinement adapter twice."}
            </InfoTip>
          </span>
        ),
        value: transformerVariant,
        onChange: setTransformerVariant,
        options: [
          { value: "distilled", label: "Distilled (default, 8 steps)" },
          { value: "dev", label: "Dev (guided, 30 steps)" },
        ],
      },
    },
    {
      id: "advanced.vaeDecoder",
      visible: isLtx25,
      skipPredicate: true,
      binding: {
        ariaLabel: "LTX-2.5 VAE decoder",
        labelNode: (
          <span className="field-label">
            VAE decoder
            <InfoTip help="video-model-settings#vae-decoder" label="About VAE decoder">
              Conv is the fast default. DiffVAE performs a separate diffusion decode for finer faces,
              textures, and on-screen detail.
            </InfoTip>
          </span>
        ),
        value: vaeDecoder,
        onChange: setVaeDecoder,
        options: [
          { value: "conv", label: "Conv VAE (default, faster)" },
          { value: "diffusion", label: "DiffVAE (higher fidelity, slower)" },
        ],
      },
    },
    {
      key: "ltx25-auto-duration-wrap",
      visible: isLtx25,
      render: () => (
        <div className="lightning-toggle studio-field span-2">
          <GeneratedOptionPanel
            as={React.Fragment}
            context={optionContext}
            items={[
              {
                id: "advanced.autoDuration",
                skipPredicate: true,
                binding: {
                  ariaLabel: "LTX-2.5 auto duration",
                  className: "checkline",
                  value: autoDuration,
                  onChange: setAutoDuration,
                  labelSuffix: (
                    <InfoTip help="video-model-settings#choose-duration-from-the-prompt" label="About duration from the prompt">
                      Uses LTX-2.5&apos;s optional duration head. Choose a manual duration under Model &amp;
                      output to turn this off and send that explicit duration instead.
                    </InfoTip>
                  ),
                },
              },
            ]}
            registry={VIDEO_OPTION_REGISTRY}
            validationSummary={validationSummary}
          />
        </div>
      ),
    },
    {
      id: "advanced.autoDurationMinSeconds",
      visible: isLtx25,
      skipPredicate: true,
      binding: {
        ariaLabel: "LTX-2.5 auto duration minimum",
        disabled: !autoDuration,
        min: LTX25_AUTO_DURATION_MIN_SECONDS,
        max: LTX25_AUTO_DURATION_MAX_SECONDS,
        step: "1",
        value: autoDurationMinSeconds,
        onChange: (raw) => {
          const next = clampLtx25AutoDurationSeconds(raw, LTX25_AUTO_DURATION_MIN_SECONDS);
          setAutoDurationMinSeconds(next);
          setAutoDurationMaxSeconds((current) => Math.max(current, next));
        },
      },
    },
    {
      id: "advanced.autoDurationMaxSeconds",
      visible: isLtx25,
      skipPredicate: true,
      binding: {
        ariaLabel: "LTX-2.5 auto duration maximum",
        disabled: !autoDuration,
        min: LTX25_AUTO_DURATION_MIN_SECONDS,
        max: LTX25_AUTO_DURATION_MAX_SECONDS,
        step: "1",
        value: autoDurationMaxSeconds,
        onChange: (raw) => {
          const next = clampLtx25AutoDurationSeconds(raw, LTX25_AUTO_DURATION_MAX_SECONDS);
          setAutoDurationMaxSeconds(next);
          setAutoDurationMinSeconds((current) => Math.min(current, next));
        },
      },
    },
    {
      id: "advanced.temporalUpsampleRounds",
      visible: isLtx25,
      skipPredicate: true,
      binding: {
        ariaLabel: "LTX-2.5 temporal upsampling",
        value: temporalUpsampleRounds,
        onChange: (raw) => setTemporalUpsampleRounds(clampLtx25TemporalUpsampleRounds(raw)),
        options: [
          { value: 0, label: "Off (default)" },
          { value: 1, label: "1 round (2× frames)" },
          { value: 2, label: "2 rounds (4× frames)" },
        ],
      },
    },
  ];

  const items = [
    {
      key: "seed",
      render: () => (
        <SamplingSeedField
          value={seed}
          onChange={(value) => setSeed(value)}
          inputProps={{
            placeholder: "Random",
            type: "number",
          }}
        />
      ),
    },
    {
      key: "steps",
      render: () => (
        <SamplingStepsField
          value={
            stepsChoice && !ltx25Dev
              ? lightningActive || stepsOffMenu
                ? ""
                : stepsOverride
              : lightningActive || stepsPinned
                ? ""
                : stepsOverride
          }
          onChange={(value) => setStepsOverride(value)}
          menu={stepsChoice && !ltx25Dev ? stepsChoice : null}
          defaultLabel={
            stepsDefaultFromModel(selectedModel) == null
              ? "Model default"
              : `${stepsDefaultFromModel(selectedModel)} (model default)`
          }
          inputProps={{
            min: String(minSteps),
            max: "80",
            disabled: lightningActive || stepsPinned,
            placeholder: lightningActive
              ? "4 (Lightning)"
              : stepsPinned
                ? `${stepsPinnedValue} (fixed schedule)`
                : /* Turbo supplies a step count but does NOT seize the control, unlike
                Lightning above: upstream's own spec table lists the 8-step MiniMax-H3
                adapter as "8 / 4", so a caller who knows the checkpoint may run it
                shorter, and `minimax_h3_sampling` honours an explicit
                `advanced.steps` over the variant's default for exactly that reason.
                So the placeholder REPORTS the recipe's count while the box stays
                editable — a knob honoured rather than rejected. */
                  activeTurboVariant
                  ? `${activeTurboVariant.sampling.steps} (Turbo)`
                  : String(stepsDefaultFromModel(selectedModel) ?? ""),
            title: lightningActive
              ? "Governed by Lightning (fast 4-step). Turn Lightning off to set steps."
              : stepsPinned
                ? `${selectedModel?.ui?.label ?? selectedModel?.name ?? "This model"} is distilled: it runs a fixed ${stepsPinnedValue}-step schedule baked into its weights and cannot render any other step count.`
                : activeTurboVariant
                  ? `${activeTurboVariant.name} is distilled for ${activeTurboVariant.sampling.steps} steps, which is what runs when this is blank. You can still set your own count.`
                  : minSteps > 1
                    ? `${selectedModel?.name ?? "This model"} needs at least ${minSteps} steps.`
                    : undefined,
            type: "number",
          }}
          selectProps={
            stepsChoice && !ltx25Dev
              ? {
                  disabled: lightningActive,
                  title: lightningActive
                    ? "Governed by Lightning (fast 4-step). Turn Lightning off to set steps."
                    : `${selectedModel?.ui?.label ?? selectedModel?.name ?? "This model"} is distilled: it renders at ${humanizedNumberMenu(stepsChoice)} steps only.`,
                }
              : undefined
          }
        />
      ),
    },
    {
      id: "advanced.guidanceScale",
      visible: Boolean(supportsGuidance),
      skipPredicate: true,
      binding: {
        value: guidanceOverride,
        onChange: setGuidanceOverride,
        placeholder: lightningActive
          ? "1 (Lightning default)"
          : (() => {
              const value = guidanceDefaultFromModel(selectedModel);
              return value == null ? "" : String(value);
            })(),
      },
    },
    {
      key: "sampler-scheduler",
      render: () => (
        <SamplerSchedulerFields
          sampler={sampler}
          scheduler={scheduler}
          samplerOptions={samplerOptions}
          schedulerOptions={schedulerOptions}
          onSamplerChange={setSampler}
          onSchedulerChange={setScheduler}
        />
      ),
    },
    {
      id: "advanced.schedulerShift",
      skipPredicate: true,
      binding: {
        disabled: selectedModel?.video?.supportsSchedulerShift === false,
        inputTitle:
          selectedModel?.video?.supportsSchedulerShift === false
            ? "This model has no native flow schedule shift."
            : undefined,
        min: "0",
        step: "any",
        placeholder:
          selectedModel?.defaults?.schedulerShift == null
            ? "Model default"
            : String(selectedModel.defaults.schedulerShift),
        value: schedulerShift ?? "",
        onChange: setSchedulerShift,
      },
    },
    {
      id: "advanced.videoConditioningStrength",
      visible: Boolean(showClipStrength),
      skipPredicate: true,
      binding: {
        label: mode === "video_bridge" ? "Left clip strength" : "Clip strength",
        value: videoConditioningStrength,
        onChange: setVideoConditioningStrength,
      },
    },
    {
      id: "advanced.bridgeRightVideoConditioningStrength",
      visible: Boolean(showClipStrength && mode === "video_bridge"),
      skipPredicate: true,
      binding: {
        value: bridgeRightVideoConditioningStrength,
        onChange: setBridgeRightVideoConditioningStrength,
      },
    },
    {
      key: "quality-segment",
      visible: Boolean(showQualitySegment),
      render: () => (
        <label
          className="video-quality-field span-2"
          title="Step-count preset for Stable Video Diffusion: Draft 15, Balanced 25, Final 30. An explicit Steps value overrides it."
        >
          Quality
          <div className="quality-segment" role="radiogroup" aria-label="Quality">
            {qualityChoices.map(([value, label]) => (
              <button
                aria-checked={quality === value}
                className={quality === value ? "active" : ""}
                key={value}
                onClick={() => setQuality(value)}
                role="radio"
                type="button"
              >
                {label}
              </button>
            ))}
          </div>
        </label>
      ),
    },
    {
      id: "advanced.videoCfgGuidanceScale",
      visible: Boolean(showsLegacyLtxGuidanceControls),
      skipPredicate: true,
      binding: {
        value: ltxVideoCfg,
        onChange: setLtxVideoCfg,
      },
    },
    {
      id: "advanced.videoStgGuidanceScale",
      visible: Boolean(showsLegacyLtxGuidanceControls),
      skipPredicate: true,
      binding: {
        value: ltxVideoStg,
        onChange: setLtxVideoStg,
      },
    },
    {
      id: "advanced.videoRescaleScale",
      visible: Boolean(showsLegacyLtxGuidanceControls),
      skipPredicate: true,
      binding: {
        value: ltxVideoRescale,
        onChange: setLtxVideoRescale,
      },
    },
    {
      id: "video.negativePrompt",
      visible: Boolean(supportsNegativePrompt),
      skipPredicate: true,
      binding: {
        className: "prompt-field span-full",
        value: negativePrompt,
        onChange: setNegativePrompt,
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
            customRenderers={VIDEO_CUSTOM_RENDERERS}
            items={modelSpecificItems}
            registry={VIDEO_OPTION_REGISTRY}
            validationSummary={validationSummary}
          />
        </StudioSettingsGroup>
      ),
    },
    {
      key: "cleared-note",
      render: () => <p className="studio-note">Cleared values → model default.</p>,
    },
  ];

  return (
    <GeneratedOptionPanel
      className="studio-grid video-settings-sampling"
      context={optionContext}
      customRenderers={VIDEO_CUSTOM_RENDERERS}
      items={items}
      registry={VIDEO_OPTION_REGISTRY}
      validationSummary={validationSummary}
    />
  );
}
