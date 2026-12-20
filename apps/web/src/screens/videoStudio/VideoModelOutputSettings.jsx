import { isLtx25VideoModel } from "./videoTierHelpers.js";
import React from "react";
import { flashAttentionAvailable } from "../../components/FlashAttentionToggle.jsx";
import { GpuSelect } from "../../components/StudioFields.jsx";
import { StudioUpdateBadge, StudioUpdateNotice, updateOptionLabel } from "../../components/StudioUpdateNotice.jsx";
import { SourcePrecisionField, TierPickerField } from "../../components/generationStudio.jsx";
import { tierLabel } from "../../quantTier.js";
import { formatDurationOption } from "../../videoModelLimits.js";
import { ModelAttribution } from "../../components/ModelAttribution.jsx";
import { InfoTip } from "../../components/InfoTip.jsx";
import { GeneratedOptionPanel } from "../../optionPanels/GeneratedOptionPanel.jsx";
import { VIDEO_OPTION_REGISTRY } from "../../optionPanels/videoSchema.js";
import { buildOptionContext } from "../../optionPanels/predicates.js";
import { VIDEO_CUSTOM_RENDERERS } from "./videoOptionRenderers.jsx";

// Settings tab › Model & output: what loads and what comes out — the model, the output shape
// (resolution, duration, frame rate), the one quantization slot, and the hardware knobs that used
// to sit in Advanced (GPU, text encoder, flash attention, prompt enhancement).
export function VideoModelOutputSettings({
  selectedModel,
  setUserModel,
  model,
  modelsForMode,
  mode,
  macVideoModels,
  createModelDownloadJob,
  recipeModelNotice,
  setResolution,
  resolution,
  resolutionOptions,
  resolutionLocked = false,
  continuousVideoSettings = null,
  continuousVideoEnabled = false,
  setDuration,
  setAutoDuration,
  duration,
  durationOptions,
  durationHint,
  fps,
  setFps,
  fpsOptions,
  fpsLocked = false,
  showAudioToggle = false,
  noAudio = false,
  setNoAudio,
  showTierPicker,
  quantTier,
  handleExecutionTierChange,
  tierPickerItems,
  tierSwitching,
  tierHasMemoryRisk,
  setRequestedGpu,
  requestedGpu,
  gpuOptions,
  activeBackend,
  flashAttn,
  setFlashAttn,
  lossyAttention,
  setLossyAttention,
  lossyAttentionError,
  supportsPromptEnhancement,
  enhancePrompt,
  setEnhancePrompt,
  supportsStockPromptEnhancement,
  supportsTextEncoderSelection,
  setTextEncoderModel,
  selectedTextEncoderModel,
  textEncoderOptions,
  selectedTextEncoderAvailable,
  defaultTextEncoderId,
  validationSummary,
}) {
  const optionContext = buildOptionContext({
    operation: mode,
    model: selectedModel ?? { type: "video" },
  });
  const modePickerModels = modelsForMode(mode).length ? modelsForMode(mode) : macVideoModels;
  const textEncoderMissing =
    !selectedTextEncoderAvailable && selectedTextEncoderModel !== defaultTextEncoderId;

  const items = [
    {
      id: "video.model",
      skipPredicate: true,
      binding: {
        className: "settings-field-model span-2",
        value: model,
        onChange: setUserModel,
        labelNode: (
          <span className="video-field-label">
            Model
            <StudioUpdateBadge item={selectedModel} />
          </span>
        ),
        /* Models gated on the selected tab (sc-5716): show only models that serve the
           active mode, falling back to the full available list if none do (a reduced
           catalog) so the picker is never empty. */
        options: [
          // A replayed recipe's unavailable model keeps its recorded id selected (SW-7541) so the
          // picker shows what the clip was made with instead of a different model's name.
          ...(recipeModelNotice && model === recipeModelNotice
            ? [{ value: model, label: `Unavailable model: ${model}`, disabled: true }]
            : []),
          ...modePickerModels.map((item) => ({
            value: item.id,
            label: updateOptionLabel(item),
          })),
        ],
        hint: (
          <>
            {/* Licence-required attribution (sc-17227 §IV.2, landed on the generation surfaces
                by sc-17161). The Models card alone is one screen a user may never revisit after
                installing; this is where the model is used. Reads the manifest field — never a
                second hard-coded copy of a string a licence specifies. */}
            <ModelAttribution model={selectedModel} className="studio-model-attribution" />
            {recipeModelNotice ? (
              <span className="field-hint" role="status">
                This clip was made with “{recipeModelNotice}”, which isn’t available. Its
                settings were restored — pick a supported model to re-run it.
              </span>
            ) : null}
          </>
        ),
      },
    },
    {
      key: "update-notice",
      render: () => <StudioUpdateNotice item={selectedModel} onUpdate={createModelDownloadJob} />,
    },
    {
      id: "advanced.resolution",
      skipPredicate: true,
      binding: {
        renderer: "select",
        className: "settings-field-aspect",
        value: resolution,
        disabled: resolutionLocked,
        onChange: setResolution,
        options: resolutionOptions.map((value) => ({
          value,
          label: value.replace("x", " × "),
        })),
      },
    },
    {
      key: "continuous-video",
      visible: Boolean(continuousVideoSettings),
      render: () => continuousVideoSettings,
    },
    {
      id: "video.duration",
      visible: !continuousVideoEnabled,
      skipPredicate: true,
      binding: {
        renderer: "select",
        className: "settings-field-count",
        labelNode: (
          <span className="field-label">
            Duration
            {durationHint ? <InfoTip help="video-studio#model--output" label="About Duration">{durationHint}</InfoTip> : null}
          </span>
        ),
        /* A MENU, never a range: `limits.durations` is the model's exact renderable set,
           and MiniMax-H3 is the case that makes the distinction visible — its supported
           `17n + 5` lattice rungs are the ONLY lengths the checkpoint renders, so a
           slider would emit durations between valid frame counts. The label
           carries the frame count because that is what the lattice is counting. */
        value: duration,
        parse: Number,
        onChange: (next) => {
          setDuration(next);
          // A manual selection is an explicit duration request. Disable duration-head
          // selection immediately so the visible value and the submitted payload agree.
          if (isLtx25VideoModel(selectedModel)) setAutoDuration(false);
        },
        options: durationOptions.map((value) => ({
          value,
          label: formatDurationOption(value, fps),
        })),
      },
    },
    {
      id: "video.fps",
      skipPredicate: true,
      binding: {
        value: fps,
        disabled: fpsLocked,
        parse: Number,
        onChange: setFps,
        options: fpsOptions.map((value) => ({
          value,
          label: `${value} fps`,
        })),
      },
    },
    {
      key: "generated-audio",
      visible: showAudioToggle,
      render: () => (
        <label className="checkline studio-field">
          <input type="checkbox" checked={noAudio} onChange={(event) => setNoAudio(event.target.checked)} />
          Mute generated audio
        </label>
      ),
    },
    {
      key: "source-precision",
      render: () => (
        /* ONE quantization slot. The two are mutually exclusive (useVideoExecutionTier): a fixed
           source precision, else the native (MLX / candle) Quant tier picker. The torch GGUF
           variant list is gone (SW-7506): no shipped model reached it, and the routing refused
           every choice but Auto. Quant tier, not the abstract Fast/Balanced/Best segment (studio-cleanup
           sc-15374): the slot names the concrete thing that will load; Quality is a Sampling knob. */
        <SourcePrecisionField model={selectedModel} className="studio-field video-source-precision" />
      ),
    },
    {
      key: "quant-tier",
      visible: Boolean(showTierPicker),
      render: () => (
        <TierPickerField
          value={quantTier}
          onChange={handleExecutionTierChange}
          items={tierPickerItems}
          tierSwitching={tierSwitching}
          tierLabel={tierLabel}
          title="Switch which installed MLX quant tier generates. Higher precision uses more memory; switching a heavy tier reloads it before the next generation."
          warning={tierHasMemoryRisk ? (
            <span className="field-hint quant-tier-memory-note">
              Higher MLX video tiers may run out of memory on long or high-resolution clips.
              Your pick is honored.
            </span>
          ) : null}
        />
      ),
    },
    {
      key: "requested-gpu",
      render: () => <GpuSelect options={gpuOptions} value={requestedGpu} onChange={setRequestedGpu} />,
    },
    {
      id: "advanced.textEncoderModel",
      visible: Boolean(supportsPromptEnhancement && supportsTextEncoderSelection),
      skipPredicate: true,
      binding: {
        ariaLabel: "Text encoder model",
        disabled: !enhancePrompt,
        value: selectedTextEncoderModel,
        onChange: setTextEncoderModel,
        labelNode: (
          <span className="field-label">
            Text encoder model
            {textEncoderMissing ? (
              <InfoTip help="video-model-settings#text-encoder-model" label="About Text encoder model" tone="warn">
                The recorded encoder is not staged on this worker. Choose the shipped default or stage the
                alternate before rendering.
              </InfoTip>
            ) : (
              <InfoTip help="video-model-settings#text-encoder-model" label="About Text encoder model">
                {textEncoderOptions.length > 1
                  ? "Only complete encoders already staged for this worker are listed."
                  : "The shipped encoder is the default. Complete operator-staged alternates appear here after Models is refreshed."}
              </InfoTip>
            )}
          </span>
        ),
        options: textEncoderOptions.map((option) => ({
          value: option.id,
          label: option.label,
        })),
        trailingOptions: textEncoderMissing ? (
          <option disabled value={selectedTextEncoderModel}>
            Previously selected encoder (not staged)
          </option>
        ) : null,
      },
    },
    {
      id: "advanced.flashAttn",
      visible: flashAttentionAvailable(activeBackend),
      binding: {
        className: "checkline flash-attn-toggle",
        value: flashAttn,
        onChange: setFlashAttn,
      },
    },
    {
      id: "advanced.lossyAttention",
      visible: Boolean(setLossyAttention),
      skipPredicate: true,
      binding: {
        backend: activeBackend,
        error: lossyAttentionError,
        value: lossyAttention,
        onChange: setLossyAttention,
      },
    },
    {
      key: "enhance-prompt",
      visible: Boolean(supportsPromptEnhancement),
      render: () => (
        <div className="studio-field span-2 video-checkline-field">
          <GeneratedOptionPanel
            as={React.Fragment}
            context={optionContext}
            items={[
              {
                id: "advanced.enhancePrompt",
                skipPredicate: true,
                binding: {
                  className: "checkline",
                  label: "Enhance prompt before generation",
                  value: enhancePrompt,
                  onChange: setEnhancePrompt,
                  labelSuffix: (
                    <InfoTip help="video-model-settings#enhance-prompt" label="About Enhance prompt">
                      {supportsStockPromptEnhancement
                        ? "Rewrites the prompt with LTX-2.5's separately downloaded stock Gemma-4 enhancer."
                        : "Rewrites the prompt with the selected text encoder before the model encodes it."}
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
  ];

  return (
    <GeneratedOptionPanel
      className="studio-grid video-settings-model"
      context={optionContext}
      customRenderers={VIDEO_CUSTOM_RENDERERS}
      items={items}
      registry={VIDEO_OPTION_REGISTRY}
      validationSummary={validationSummary}
    />
  );
}
