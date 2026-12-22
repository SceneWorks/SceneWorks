import React from "react";
import { ModelAttribution } from "../../components/ModelAttribution.jsx";
import { StudioUpdateBadge, StudioUpdateNotice, updateOptionLabel } from "../../components/StudioUpdateNotice.jsx";
import { SourcePrecisionField, TierPickerField } from "../../components/generationStudio.jsx";
import { GpuSelect } from "../../components/StudioFields.jsx";
import { flashAttentionAvailable } from "../../components/FlashAttentionToggle.jsx";
import { tierLabel } from "../../quantTier.js";
import { mossAccelerationAvailable } from "../../mossImageComponents.js";
import { mossAccelerationChoice, mossAccelerationChoices } from "../../mossImageStudio.js";
import { InfoTip } from "../../components/InfoTip.jsx";
import { HelpLink } from "../../help/HelpLink.jsx";
import { GeneratedOptionPanel } from "../../optionPanels/GeneratedOptionPanel.jsx";
import { IMAGE_OPTION_REGISTRY } from "../../optionPanels/imageSchema.js";
import { buildOptionContext } from "../../optionPanels/predicates.js";
import { IMAGE_CUSTOM_RENDERERS } from "./imageOptionRenderers.jsx";

// Settings tab › Model & output: the model, its size and count, which build loads (source
// precision / quant tier), and the hardware/precision knobs that used to sit in Advanced (GPU,
// text encoder, flash attention, enhance prompt, full precision). Every control keeps the
// availability condition it had in the settings bar or Advanced.
export function ImageModelSettings({
  selectedModel,
  setModel,
  model,
  pickerModels,
  modeLabel,
  setActiveView,
  createModelDownloadJob,
  mossEdit,
  mossDmd,
  mossImage = {},
  selectMossAcceleration,
  mossComponents,
  mossDownload,
  mossDownloadProgress,
  downloadMossAcceleration,
  downloadMossEnhancer,
  handleResolutionChange,
  resolution,
  sizeEnvelope,
  sizeRequest,
  setSizeRequest,
  patchGridNotice,
  nativeResolutionNotice,
  setCount,
  count,
  datasetBatchMode = false,
  showTierPicker,
  quantTier,
  handleTierChange,
  tierPickerItems,
  tierSwitching,
  tierSuggested,
  confirmTier,
  tierBelowFloor,
  qualityFloor,
  tierExplicit,
  // Hardware / precision (formerly Advanced).
  moss,
  setRequestedGpu,
  requestedGpu,
  gpuOptions,
  supportsTextEncoderSelection,
  setTextEncoderModel,
  selectedTextEncoderModel,
  textEncoderOptions,
  selectedTextEncoderAvailable,
  defaultTextEncoderId,
  activeBackend,
  flashAttn,
  setFlashAttn,
  lossyAttention,
  setLossyAttention,
  lossyAttentionError,
  promptEnhance,
  enhancePrompt,
  setEnhancePrompt,
  setMossField,
  validationSummary,
}) {
  const optionContext = buildOptionContext({
    operation: mossEdit ? "edit_image" : "text_to_image",
    model: selectedModel ?? { type: "image" },
  });

  const mossEnhancerPurpose = selectedModel?.conditionalPurposes?.moss_prompt_enhancer;
  const mossEnhancerState = mossEnhancerPurpose?.blocked ? "blocked" : mossEnhancerPurpose?.installState ?? "missing";
  const modelUnavailable = Boolean(model && pickerModels.length > 0 && !pickerModels.some((item) => item.id === model));
  const textEncoderMissing = !selectedTextEncoderAvailable && selectedTextEncoderModel !== defaultTextEncoderId;

  const items = [
    {
      key: "update-notice",
      render: () => (
        <div className="span-full image-model-update">
          <StudioUpdateNotice item={selectedModel} onUpdate={createModelDownloadJob} />
        </div>
      ),
    },
    {
      id: "image.model",
      skipPredicate: true,
      binding: {
        className: "settings-field settings-field-model span-2",
        value: model,
        onChange: setModel,
        labelNode: (
          <span className="studio-field-label">
            Model
            <StudioUpdateBadge item={selectedModel} />
          </span>
        ),
        leadingOptions: modelUnavailable ? (
          <option value={model} disabled>Unavailable model: {model}</option>
        ) : null,
        options: pickerModels.map((item) => ({ value: item.id, label: updateOptionLabel(item) })),
        hint: (
          <>
            {modelUnavailable ? (
              <span className="field-hint" role="status">
                This saved model is no longer available. Choose a supported model to generate again.
              </span>
            ) : null}
            {!pickerModels.length ? (
              <span className="field-hint" role="status">
                No installed model supports {modeLabel} generation.{" "}
                <button onClick={() => setActiveView("Models")} type="button">
                  Browse models
                </button>{" "}
                <HelpLink anchor="getting-an-image-model" topic="image-studio" />
              </span>
            ) : null}
            {/* Licence-required attribution (MiniMax-H3-Image §IV.2, SW-7100): the generation
                surface, from the manifest field, as Video Studio does. */}
            <ModelAttribution model={selectedModel} className="studio-model-attribution" />
          </>
        ),
      },
    },
    {
      id: "advanced.resolution",
      visible: !datasetBatchMode,
      skipPredicate: true,
      binding: {
        value: resolution,
        onChange: handleResolutionChange,
        envelope: sizeEnvelope,
        request: sizeRequest,
        onRequestChange: setSizeRequest,
        // sc-25681: informational only — the size is never restricted.
        info: patchGridNotice || nativeResolutionNotice ? (
          <>
            {patchGridNotice ? <span role="note">{patchGridNotice}</span> : null}
            {nativeResolutionNotice ? <span role="note">{nativeResolutionNotice}</span> : null}
          </>
        ) : null,
      },
    },
    {
      id: "image.count",
      visible: !datasetBatchMode,
      skipPredicate: true,
      binding: {
        className: "settings-field settings-field-count",
        value: count,
        parse: Number,
        onChange: setCount,
      },
    },
    {
      key: "source-precision",
      render: () => (
        /* Quant tier belongs with the everyday model knobs, not buried behind a disclosure
           (studio-cleanup sc-15374): it names the build that will actually load. */
        <SourcePrecisionField model={selectedModel} className="settings-field settings-field-tier studio-field" />
      ),
    },
    {
      key: "quant-tier",
      visible: Boolean(showTierPicker),
      render: () => (
        <TierPickerField
          className="settings-field settings-field-tier"
          value={quantTier}
          onChange={handleTierChange}
          items={tierPickerItems}
          tierSwitching={tierSwitching}
          tierLabel={tierLabel}
          suggested={tierSuggested}
          onConfirm={confirmTier}
          title="Switch which installed quant tier generates, for A/B comparison. Higher precision = larger memory footprint; switching a heavy tier reloads it before the next generation. Tiers you haven't downloaded are shown but disabled — install them from the Models page to enable."
          warning={tierBelowFloor ? (
            <span className="field-hint quant-tier-floor-note">
              {tierLabel(quantTier)} is below the {tierLabel(qualityFloor)} recommended for{" "}
              {selectedModel?.name ?? "this model"} — it can look washed or lose fine detail
              here (quantization error is amplified under CFG).
              {tierExplicit ? " Your pick is honored." : ""}
            </span>
          ) : null}
        />
      ),
    },
    {
      id: "advanced.mossImage.acceleration",
      visible: mossAccelerationAvailable(selectedModel),
      binding: {
        value: mossDmd ? mossAccelerationChoice(mossImage) : "off",
        onChange: selectMossAcceleration,
        options: [
          { value: "off", label: "Off" },
          ...mossAccelerationChoices(selectedModel).map(({ value, label }) => ({ value, label })),
        ],
      },
    },
    {
      key: "moss-download-status",
      // The edit adapter has its own install control beside the edit references.
      visible: Boolean(mossDmd && !mossComponents.ready && mossComponents.purpose !== "moss_image_edit"),
      render: () => (
        <div className="span-full moss-acceleration-download" role="status">
          <p>{mossAccelerationChoices(selectedModel).find(({ value }) => value === mossAccelerationChoice(mossImage))?.name ?? "Acceleration"} package: {mossDownload.busy ? "queueing" : mossComponents.state}. {mossDownloadProgress || "Install the selected acceleration components before generating."}</p>
          <button type="button" disabled={mossDownload.busy} onClick={downloadMossAcceleration}>Download acceleration components</button>
        </div>
      ),
    },
    {
      key: "moss-download-error",
      visible: Boolean(mossDownload.error),
      render: () => <p role="alert">{mossDownload.error}</p>,
    },
    {
      key: "requested-gpu",
      render: () => <GpuSelect options={gpuOptions} value={requestedGpu} onChange={setRequestedGpu} />,
    },
    {
      id: "advanced.textEncoderModel",
      visible: Boolean(supportsTextEncoderSelection),
      skipPredicate: true,
      binding: {
        className: "span-2",
        ariaLabel: "Text encoder model",
        value: selectedTextEncoderModel,
        onChange: setTextEncoderModel,
        labelNode: (
          <span className="field-label">
            Text encoder model
            <InfoTip
              help="image-model-settings#text-encoder-model"
              label="About Text encoder model"
              tone={textEncoderMissing ? "warn" : undefined}
            >
              {textEncoderMissing
                ? "The recorded encoder is no longer staged. Choose the model default or restore that encoder before generating."
                : textEncoderOptions.length > 1
                  ? "Only compatible installed encoders verified by this model's engine contract are listed."
                  : "The model encoder is the default. Compatible built-in, imported, and external choices appear after Models is refreshed."}
            </InfoTip>
          </span>
        ),
        options: textEncoderOptions.map((option) => ({ value: option.id, label: option.label })),
        trailingOptions: textEncoderMissing ? (
          <option disabled value={selectedTextEncoderModel}>
            Previously selected encoder (not staged)
          </option>
        ) : null,
      },
    },
    {
      id: "advanced.flashAttn",
      visible: !moss && flashAttentionAvailable(activeBackend),
      binding: {
        className: "checkline flash-attn-toggle",
        value: flashAttn,
        onChange: setFlashAttn,
      },
    },
    {
      id: "advanced.lossyAttention",
      visible: Boolean(setLossyAttention && !mossEdit),
      // Skip static predicate so replayed recipes with lossy attention stay visible with their blocking error.
      skipPredicate: true,
      binding: {
        backend: activeBackend,
        error: lossyAttentionError,
        value: lossyAttention,
        onChange: setLossyAttention,
      },
    },
    {
      id: "advanced.enhancePrompt",
      visible: Boolean(promptEnhance),
      skipPredicate: true,
      binding: {
        className: "checkline prompt-enhance-toggle",
        value: enhancePrompt,
        onChange: setEnhancePrompt,
        labelSuffix: (
          <InfoTip help="image-model-settings#enhance-prompt" label="About Enhance prompt">
            Have the model&apos;s native prompt enhancer rewrite your prompt before generating. FLUX 3 uses its separately installed optional upsampler. MOSS-Image captions the prompt with the text encoder its job already loaded (an optional 5.3 GB download adds the encoder&apos;s output head). The saved recipe records the original and effective prompts, including any safe fallback. Distinct from Refine; off by default.
          </InfoTip>
        ),
      },
    },
    {
      key: "moss-enhancer-download",
      visible: Boolean(moss && !mossEdit && promptEnhance && enhancePrompt && mossEnhancerState !== "installed"),
      render: () => (
        <div className="span-full moss-acceleration-download" role="status">
          <p>Prompt enhancer: {mossDownload.busy ? "queueing" : mossEnhancerState}. {mossDownloadProgress || "MOSS writes its caption with the text encoder it already loads; it needs that model's output head (5.3 GB, Qwen3.5-9B, Apache-2.0) before generating."}</p>
          <button type="button" disabled={mossDownload.busy || mossEnhancerState === "blocked" || !downloadMossEnhancer} onClick={downloadMossEnhancer}>Download prompt enhancer</button>
        </div>
      ),
    },
    {
      id: "advanced.mossImage.prompt_enhancer",
      visible: Boolean(moss && !mossEdit && promptEnhance && enhancePrompt && setMossField),
      binding: {
        value: mossImage.prompt_enhancer ?? {},
        onChange: (next) => setMossField("prompt_enhancer", next),
      },
    },
  ];

  return (
    <GeneratedOptionPanel
      className="studio-grid image-model-settings"
      context={optionContext}
      customRenderers={IMAGE_CUSTOM_RENDERERS}
      items={items}
      registry={IMAGE_OPTION_REGISTRY}
      validationSummary={validationSummary}
    />
  );
}
