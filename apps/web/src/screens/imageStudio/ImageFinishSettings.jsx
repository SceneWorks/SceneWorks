import React from "react";
import { showTransparencyToggle, transparencyPromptSuggestion, TRANSPARENCY_PROMPT_HINT } from "../../qwenAlpha.js";
import { isOfferedUpscaleEngine, upscaleEngineHasCreativity, upscaleEngineHasSoftness, upscaleEngineIsRestoration, upscaleFactorsForEngine } from "../../upscaleEngines.js";
import { irisRestoreControls } from "../../irisRestore.js";
import { InfoTip } from "../../components/InfoTip.jsx";
import { GeneratedOptionPanel } from "../../optionPanels/GeneratedOptionPanel.jsx";
import { IMAGE_OPTION_REGISTRY } from "../../optionPanels/imageSchema.js";
import { buildOptionContext } from "../../optionPanels/predicates.js";
import { IMAGE_CUSTOM_RENDERERS } from "./imageOptionRenderers.jsx";

// Settings tab › Upscale & finish: what happens after the denoise — upscale / restoration,
// hires.fix, the decoder (alternate decoders, PiD), and RGBA output. Same controls and
// conditions as the Advanced section they came from; mutual exclusions run through the
// declared OptionSpec effects.
export function ImageFinishSettings({
  selectedModel,
  supportsGuidance,
  transparentBackground,
  setTransparentBackground,
  prompt,
  setPromptFromUser,
  showPidToggle,
  usePid,
  upscaleEnabled,
  hiresFixEnabled,
  setUsePid,
  setDecoder,
  setPidTarget,
  pidTarget,
  pidDecodeNotice,
  showDecoderPicker,
  decoder,
  decoderOptions,
  setUpscaleEnabled,
  setHiresFixEnabled,
  upscaleEngine,
  setUpscaleFactor,
  upscaleFactor,
  handleUpscaleEngineChange,
  availableUpscaleEngines,
  setUpscaleRestore,
  setRestorePlanStatus,
  restorePlanBody,
  token,
  upscaleRestore,
  setUpscaleSoftness,
  upscaleSoftness,
  setUpscaleCreativity,
  upscaleCreativity,
  hiresFixDisabledReason,
  hiresFixDisabled,
  setHiresFixSteps,
  hiresFixSteps,
  setHiresFixDenoisingStrength,
  hiresFixDenoisingStrength,
  setHiresFixUpscaleBy,
  hiresFixUpscaleBy,
  hiresFixTargetInvalid,
  hiresFixTargetWidth,
  hiresFixTargetHeight,
  setHiresFixCfgScale,
  hiresFixCfgScale,
  validationSummary,
}) {
  const optionContext = buildOptionContext({
    operation: "text_to_image",
    model: selectedModel ?? { type: "image" },
  });

  // Declared OptionSpec.effects drive mutual exclusions:
  // - image.upscale.enabled -> clear image.hiresFix.enabled, clear advanced.usePid
  // - image.hiresFix.enabled -> clear image.upscale.enabled, clear advanced.usePid
  // - advanced.decoder (nonNative) -> clear advanced.usePid
  // - advanced.usePid (enabled) -> selectNative advanced.decoder, exclude image.hiresFix/upscale
  const effectSetters = {
    "image.hiresFix.enabled": setHiresFixEnabled,
    "image.hiresFix": setHiresFixEnabled,
    "image.upscale.enabled": setUpscaleEnabled,
    "image.upscale": setUpscaleEnabled,
    "advanced.usePid": setUsePid,
    "advanced.decoder": setDecoder,
  };

  const items = [
    {
      id: "image.upscale.enabled",
      skipPredicate: true,
      binding: {
        className: "checkline upscale-toggle",
        tooltip: usePid ? "Disabled while the PiD decoder is on — PiD already super-resolves to 2K/4K." : undefined,
        disabled: usePid,
        value: upscaleEnabled,
        onChange: setUpscaleEnabled,
      },
    },
    {
      id: "image.upscale.factor",
      visible: !upscaleEngineIsRestoration(upscaleEngine),
      skipPredicate: true,
      binding: {
        disabled: !upscaleEnabled || usePid,
        value: upscaleFactor,
        parse: Number,
        onChange: setUpscaleFactor,
        options: upscaleFactorsForEngine(upscaleEngine).map((factor) => ({
          value: factor,
          label: `${factor}x`,
        })),
      },
    },
    {
      id: "image.upscale.engine",
      skipPredicate: true,
      binding: {
        disabled: !upscaleEnabled || usePid,
        value: upscaleEngine,
        onChange: handleUpscaleEngineChange,
        // A saved engine SceneWorks no longer ships (the retired `aura-sr`) stays selected as an
        // unavailable choice rather than silently becoming another upscaler (SW-7541).
        options: [
          ...(upscaleEngine && !isOfferedUpscaleEngine(upscaleEngine)
            ? [{ value: upscaleEngine, label: `Unavailable engine: ${upscaleEngine}`, disabled: true }]
            : []),
          ...availableUpscaleEngines.map((engine) => ({
            value: engine.key,
            label: engine.label,
          })),
        ],
        hint: upscaleEnabled && upscaleEngine && !isOfferedUpscaleEngine(upscaleEngine) ? (
          <span className="field-hint" role="status">
            This saved upscale engine is no longer supported. Choose a supported engine to generate again.
          </span>
        ) : undefined,
      },
    },
    {
      id: "image.upscale.softness",
      visible: upscaleEngineHasSoftness(upscaleEngine),
      // Predicate checks upscale engine family (`seedvr2`), not the base image model.
      skipPredicate: true,
      binding: {
        ariaLabel: "SeedVR2 detail (softness)",
        disabled: !upscaleEnabled || usePid,
        value: upscaleSoftness,
        parse: Number,
        onChange: setUpscaleSoftness,
        valueDisplay: upscaleSoftness.toFixed(2),
      },
    },
    {
      id: "image.upscale.creativity",
      visible: upscaleEngineHasCreativity(upscaleEngine),
      skipPredicate: true,
      binding: {
        ariaLabel: "Kandinsky ImageSR creativity",
        disabled: !upscaleEnabled || usePid,
        value: upscaleCreativity,
        parse: Number,
        onChange: setUpscaleCreativity,
        valueDisplay: String(upscaleCreativity),
      },
    },
    /* Iris restoration (sc-25683): scale / input sizing / colour fix, with the engine
       planner's processing + output dimensions for THIS generation's size shown before
       submission (a budgeted result is labelled as such). */
    {
      id: "image.upscale.scale",
      visible: upscaleEngineIsRestoration(upscaleEngine) && upscaleEnabled && !usePid,
      skipPredicate: true,
      binding: {
        renderer: "irisRestore",
        idPrefix: "studio-iris",
        value: upscaleRestore,
        onChange: (next) => setUpscaleRestore(irisRestoreControls(next)),
        onStatus: setRestorePlanStatus,
        planBody: restorePlanBody,
        token,
      },
    },
    {
      id: "image.hiresFix.enabled",
      // Remains rendered (disabled with reason) when unsupported by the current mode/model.
      skipPredicate: true,
      binding: {
        className: "checkline hires-fix-toggle",
        tooltip: hiresFixDisabledReason,
        disabled: hiresFixDisabled,
        value: hiresFixEnabled,
        onChange: setHiresFixEnabled,
      },
    },
    {
      id: "image.hiresFix.steps",
      visible: Boolean(hiresFixEnabled),
      skipPredicate: true,
      binding: {
        ariaLabel: "Hires Steps",
        value: hiresFixSteps,
        parse: Number,
        onChange: setHiresFixSteps,
      },
    },
    {
      id: "image.hiresFix.denoisingStrength",
      visible: Boolean(hiresFixEnabled),
      skipPredicate: true,
      binding: {
        ariaLabel: "Hires Denoising Strength",
        value: hiresFixDenoisingStrength,
        parse: Number,
        onChange: setHiresFixDenoisingStrength,
        valueDisplay: hiresFixDenoisingStrength.toFixed(2),
      },
    },
    {
      id: "image.hiresFix.upscaleBy",
      visible: Boolean(hiresFixEnabled),
      skipPredicate: true,
      binding: {
        ariaLabel: "Hires Upscale by",
        value: hiresFixUpscaleBy,
        parse: Number,
        onChange: setHiresFixUpscaleBy,
        options: [1.25, 1.5, 1.75, 2, 2.5, 3, 4].map((factor) => ({
          value: factor,
          label: `${factor}x`,
        })),
        hint: (
          <span
            className="field-hint"
            role={hiresFixTargetInvalid ? "alert" : undefined}
          >
            Output {hiresFixTargetWidth}×{hiresFixTargetHeight}
            {hiresFixTargetInvalid ? " · exceeds 4096px limit" : ""}
          </span>
        ),
      },
    },
    {
      id: "image.hiresFix.cfgScale",
      visible: Boolean(hiresFixEnabled),
      skipPredicate: true,
      binding: {
        ariaLabel: "Hires CFG Scale",
        disabled: !supportsGuidance,
        tooltip: supportsGuidance
          ? "Blank inherits the first-pass CFG scale."
          : "This model does not use CFG.",
        value: supportsGuidance ? hiresFixCfgScale : "",
        onChange: setHiresFixCfgScale,
      },
    },
    {
      id: "advanced.decoder",
      visible: Boolean(showDecoderPicker),
      skipPredicate: true,
      binding: {
        className: "alternate-decoder-select span-2",
        value: decoder,
        onChange: setDecoder,
        labelNode: (
          <span className="studio-field-label">
            Decoder <span className="badge">Experimental</span>
            <InfoTip help="image-model-settings#decoder" label="About Decoder">
              Alternate decode only; the model, text encoder, and native VAE remain installed. Output licensing
              appends the selected decoder component.
            </InfoTip>
          </span>
        ),
        leadingOptions: <option value="native">Native VAE (default)</option>,
        options: decoderOptions.map((option) => {
          const mib = option.estimatedSizeBytes
            ? Math.round(option.estimatedSizeBytes / (1024 * 1024))
            : null;
          return {
            value: option.id,
            disabled: !option.available,
            label: `${option.label}${mib ? ` (+${mib} MiB)` : ""}${option.available ? "" : " — install component"}`,
          };
        }),
      },
    },
    {
      id: "advanced.usePid",
      visible: Boolean(showPidToggle),
      skipPredicate: true,
      binding: {
        className: "checkline pid-decoder-toggle",
        disabled: upscaleEnabled || hiresFixEnabled,
        value: usePid,
        onChange: setUsePid,
        labelSuffix: <> <span className="badge badge-nc">Non-Commercial</span></>,
      },
    },
    {
      id: "advanced.pidTarget",
      visible: Boolean(showPidToggle && usePid),
      skipPredicate: true,
      binding: {
        className: "pid-target-select",
        value: pidTarget,
        onChange: setPidTarget,
        options: [
          { value: "4k", label: "4K · max detail" },
          { value: "2k", label: "2K · faster" },
        ],
        hint: pidDecodeNotice ? (
          <span className="field-hint pid-decode-hint" role="status">
            {pidDecodeNotice.message}
          </span>
        ) : null,
      },
    },
    /* sc-24113 — native transparency. Rendered only when the selected model advertises
       four-channel decode (`supportsAlphaOutput`), because a cut-out toggle on a model
       that can only emit opaque RGB is a control that always fails. Hidden rather than
       disabled: a control that can never apply here is noise, not information. */
    {
      id: "advanced.transparentBackground",
      visible: showTransparencyToggle(selectedModel),
      binding: {
        className: "checkline transparency-toggle span-2",
        value: transparentBackground,
        onChange: setTransparentBackground,
        /* The other half of the control, and the non-obvious one. There is no transparency
           MODE in this model: the toggle only keeps the alpha channel, and whether that
           channel holds a cut-out is decided by the PROMPT. Without this the toggle hands
           back a fully opaque RGBA PNG and reads as broken.

           Offered, never applied: the wording goes into the prompt the user can see and
           edit, on a button they press. `transparencyPromptSuggestion` returns null once the
           prompt already says it, so re-running never accretes the sentence. */
        after: transparencyPromptSuggestion(prompt, transparentBackground) ? (
          <p className="transparency-prompt-hint span-full">
            This model has no transparency mode — ask for it in the prompt.{" "}
            <button
              className="hero-link"
              onClick={() =>
                setPromptFromUser(
                  transparencyPromptSuggestion(prompt, transparentBackground),
                )
              }
              type="button"
            >
              Add “{TRANSPARENCY_PROMPT_HINT}”
            </button>
          </p>
        ) : null,
      },
    },
  ];

  return (
    <GeneratedOptionPanel
      className="studio-grid image-finish-settings"
      context={optionContext}
      customRenderers={IMAGE_CUSTOM_RENDERERS}
      effectSetters={effectSetters}
      items={items}
      registry={IMAGE_OPTION_REGISTRY}
      validationSummary={validationSummary}
    />
  );
}
