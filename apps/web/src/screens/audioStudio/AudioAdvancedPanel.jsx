import React from "react";
import { GeneratedOptionPanel } from "../../optionPanels/GeneratedOptionPanel.jsx";
import { AUDIO_OPTION_REGISTRY } from "../../optionPanels/audioSchema.js";
import { buildOptionContext } from "../../optionPanels/predicates.js";

export function AudioAdvancedPanel({
  setSeed,
  seed,
  showGuidance,
  setGuidance,
  guidance,
  schedulerShift,
  setSchedulerShift,
  showSchedulerShift,
  selectedModel,
  showSteps,
  setSteps,
  steps,
  songModel,
  guidanceEnabled,
  setGuidanceEnabled,
  setSongGuidance,
  songGuidance,
  setMaxNewTokensPerSegment,
  maxNewTokensPerSegment,
  setRepetitionPenalty,
  repetitionPenalty,
  showOutputLimiter,
  setOutputLimiter,
  outputLimiter,
  showNegative,
  negativePromptCfgOff,
  setNegativePrompt,
  negativePrompt,
  sampleRates,
  validationSummary,
}) {
  const optionContext = buildOptionContext({
    model: selectedModel ?? { type: "audio" },
  });

  const items = [
    {
      id: "audio.seed",
      skipPredicate: true,
      binding: {
        value: seed,
        onChange: setSeed,
      },
    },
    /* Diffusion sampling knobs. Steps (the solver step count) rides the top-level request
       both the Sound FX (MOSS) and Music (ACE-Step) samplers read. Guidance (the CFG scale)
       surfaces only when the model advertises guidance support — MOSS does; the
       guidance-distilled ACE-Step turbo does NOT, so it stays hidden rather than sent (the
       gen-core floor would reject it). Cleared ⇒ the model's own default; the floor
       range-checks any value sent, so no hardcoded ceiling is baked into the input. */
    {
      id: "audio.guidance",
      key: "audio-guidance-diffusion",
      visible: Boolean(showGuidance),
      skipPredicate: true,
      binding: {
        value: guidance,
        onChange: setGuidance,
      },
    },
    {
      id: "audio.schedulerShift",
      visible: Boolean(showSchedulerShift),
      skipPredicate: true,
      binding: {
        placeholder:
          selectedModel?.defaults?.schedulerShift == null
            ? "Model default"
            : String(selectedModel.defaults.schedulerShift),
        value: schedulerShift,
        onChange: setSchedulerShift,
      },
    },
    {
      id: "audio.steps",
      visible: Boolean(showSteps),
      skipPredicate: true,
      binding: {
        value: steps,
        onChange: setSteps,
      },
    },
    /* YuE song knobs (sc-19385, R5). Defaults are upstream's published values: guidance on
       (1.5 first section / 1.2 after), 3000 tokens per section, repetition penalty 1.1.
       Cleared ⇒ omitted ⇒ the model default. The native segmented-song provider reads
       scales 0–1 as guidance off; the switch also explicitly disables guidance. */
    {
      id: "audio.guidanceEnabled",
      visible: Boolean(songModel),
      skipPredicate: true,
      binding: {
        className: "checkline",
        value: Boolean(guidanceEnabled),
        onChange: setGuidanceEnabled,
      },
    },
    {
      id: "audio.guidance",
      key: "audio-guidance-song",
      visible: Boolean(songModel),
      skipPredicate: true,
      binding: {
        label: "Guidance scale",
        disabled: !guidanceEnabled,
        min: "0",
        step: "any",
        placeholder: "1.5 → 1.2 (default)",
        value: songGuidance,
        onChange: setSongGuidance,
      },
    },
    {
      id: "audio.maxNewTokensPerSegment",
      visible: Boolean(songModel),
      skipPredicate: true,
      binding: {
        value: maxNewTokensPerSegment,
        onChange: setMaxNewTokensPerSegment,
      },
    },
    {
      id: "audio.repetitionPenalty",
      visible: Boolean(songModel),
      skipPredicate: true,
      binding: {
        value: repetitionPenalty,
        onChange: setRepetitionPenalty,
      },
    },
    {
      id: "audio.outputLimiter",
      visible: Boolean(songModel && showOutputLimiter),
      skipPredicate: true,
      binding: {
        value: outputLimiter,
        onChange: setOutputLimiter,
        options: [
          { value: "", label: "Model default (clamp)" },
          { value: "clamp", label: "Clamp — hard-clip peaks" },
          { value: "rescale", label: "Rescale — normalize the whole stem" },
        ],
      },
    },
    /* Negative prompt — the traits to steer away from. Capability-gated: surfaced only when
       the model advertises negative-prompt support (audio.supportsNegativePrompt). The
       guidance-distilled ACE-Step turbo advertises none, so it stays hidden; a music model
       that supports it renders this and rides it through as GenerationRequest.negative_prompt. */
    {
      id: "audio.negativePrompt",
      visible: Boolean(showNegative),
      skipPredicate: true,
      binding: {
        ariaLabel: "Negative prompt",
        disabled: Boolean(negativePromptCfgOff),
        value: negativePrompt,
        onChange: setNegativePrompt,
      },
    },
    /* Sample rate the model emits at (audio.sampleRates). Capability-driven, never
       hardcoded — and read-only: the output rate is a fixed property of the model's
       vocoder (Kokoro is 24 kHz mono), not a request knob the audio route accepts, so it
       is surfaced for transparency rather than sent in the payload. */
    {
      key: "sample-rate",
      visible: sampleRates.length > 0,
      render: () => (
        <label>
          Sample rate
          <select disabled value={String(sampleRates[0])}>
            {sampleRates.map((rate) => (
              <option key={rate} value={String(rate)}>
                {rate} Hz
              </option>
            ))}
          </select>
        </label>
      ),
    },
  ];

  return (
    <GeneratedOptionPanel
      className="advanced-panel"
      context={optionContext}
      items={items}
      registry={AUDIO_OPTION_REGISTRY}
      validationSummary={validationSummary}
    />
  );
}
