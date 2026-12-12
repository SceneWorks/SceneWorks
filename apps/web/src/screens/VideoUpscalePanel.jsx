// Standalone video-upscale control for the Video Studio (epic 4811 / sc-4816) —
// SceneWorks' first video upscaler. Picks a source video clip and submits a
// `video_upscale` job (native-MLX SeedVR2 one-step super-resolution) via the generic
// /api/v1/jobs endpoint (createVideoUpscaleJob). It is a post-process on an existing
// clip, NOT a generation mode, so it lives in its own card rather than the mode picker.
import React, { useMemo, useState } from "react";

import { VideoSourcePickerField } from "../components/AssetPicker.jsx";
import { HelpLink } from "../help/HelpLink.jsx";
import { usePortableFeedback } from "../hooks/usePortableFeedback.js";
import { DEFAULT_CAPABILITIES, featureBlock } from "../modelEligibility.js";
import { portableFeedbackBlocks, portableFeedbackStatus } from "../portableFeedbackState.js";
import { GeneratedOptionControl } from "../optionPanels/GeneratedOptionControl.jsx";
import { VIDEO_OPTION_REGISTRY } from "../optionPanels/videoSchema.js";
import { buildOptionContext } from "../optionPanels/predicates.js";
import { issue, summarize } from "../validation/issues.js";

// SeedVR2 is the only Mac engine (no torch path). 7B (sc-5197) / int8 (sc-5198) are
// tracked engine follow-ups, so the variant is fixed to 3B here.
const VIDEO_UPSCALE_ENGINES = [{ id: "seedvr2", label: "SeedVR2", model: "seedvr2_3b", factors: [2, 4] }];

export function VideoUpscalePanel({
  characters = [],
  videoAssets = [],
  selectedAsset = null,
  createVideoUpscaleJob,
  importAsset,
  macCapabilities = DEFAULT_CAPABILITIES,
  onSubmitted,
  projectId,
}) {
  const engine = VIDEO_UPSCALE_ENGINES[0];
  const [sourceAssetId, setSourceAssetId] = useState(
    selectedAsset?.type === "video" ? selectedAsset.id : "",
  );
  const [factor, setFactor] = useState(2);
  const [softness, setSoftness] = useState(0);
  const [submitting, setSubmitting] = useState(false);

  const block = featureBlock(macCapabilities, "videoUpscale");
  const source = useMemo(
    () => videoAssets.find((asset) => asset.id === sourceAssetId) ?? null,
    [videoAssets, sourceAssetId],
  );
  const srcW = source?.file?.width;
  const srcH = source?.file?.height;
  const targetLabel = srcW && srcH ? `${srcW * factor} × ${srcH * factor}` : null;
  const canSubmit = Boolean(sourceAssetId) && !block && !submitting;
  const portableDraft = {
    sourceAssetId,
    factor,
    engine: engine.id,
    model: engine.model,
    softness,
    displayName: source?.displayName
      ? `${source.displayName} (${factor}x upscaled)` : undefined,
  };
  const portableFeedback = usePortableFeedback("videoUpscale", portableDraft, null, canSubmit);
  const portableRefusal = portableFeedback?.state === "invalid" ? portableFeedback.refusal : null;
  const validationSummary = portableRefusal
    ? summarize([issue.error(portableRefusal.field, portableRefusal.detail)])
    : null;
  const optionContext = buildOptionContext({ operation: "videoUpscale", model: { type: "video" } });

  // A `function` declaration rather than an arrow: this is the video lane's `buildUpscaleJobBody`
  // — the one place a `video_upscale` knob would be added — and it is registered in
  // `ADVANCED_BUILDERS` as posting NO `advanced` map, so the coverage lint reads its body by name
  // (sc-15956 review). The lint's locator needs `function onUpscale`.
  async function onUpscale() {
    if (!canSubmit || portableFeedbackBlocks(portableFeedback)) return;
    setSubmitting(true);
    try {
      const job = await createVideoUpscaleJob?.(portableDraft);
      if (job && onSubmitted) onSubmitted(job);
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <aside className="upscale-card" data-testid="video-upscale-panel">
      <h3>Upscale video</h3>
      <p className="upscale-card-sub">{engine.label} · one-step super-resolution (Mac / MLX)</p>
      {block ? (
        <p className="mac-feature-block">
          {block.text} <HelpLink anchor="upscale-video" topic="video-studio" />
        </p>
      ) : null}
      <VideoSourcePickerField
        assets={videoAssets}
        buttonLabel="Select clip"
        characters={characters}
        emptyLabel="No source clip selected"
        importAsset={importAsset}
        label="Source clip"
        onChange={setSourceAssetId}
        projectId={projectId}
        value={sourceAssetId}
      />
      <div className="upscale-field">
        <span className="upscale-field-label">Scale</span>
        <div className="upscale-chip-row">
          {engine.factors.map((value) => (
            <button
              className={factor === value ? "motion-chip active" : "motion-chip"}
              disabled={Boolean(block)}
              key={value}
              onClick={() => setFactor(value)}
              type="button"
            >
              {value}×
            </button>
          ))}
        </div>
      </div>
      <GeneratedOptionControl
        binding={{
          className: "upscale-field",
          disabled: Boolean(block),
          labelNode: <span className="upscale-field-label">Softness {softness.toFixed(2)}</span>,
          onChange: setSoftness,
          parse: Number,
          value: softness,
        }}
        ctx={optionContext}
        spec={VIDEO_OPTION_REGISTRY.require("videoUpscale.softness")}
        validationSummary={validationSummary}
      />
      {targetLabel ? <p className="upscale-card-sub">Output ≈ {targetLabel}</p> : null}
      {portableRefusal ? <p role="alert">{portableRefusal.detail}</p> : null}
      {portableFeedbackStatus(portableFeedback) ? <p role="status">{portableFeedbackStatus(portableFeedback)}</p> : null}
      <button className="prompt-cta" disabled={!canSubmit || portableFeedbackBlocks(portableFeedback)} onClick={onUpscale} type="button">
        {submitting ? "Upscaling…" : "Upscale clip"}
      </button>
    </aside>
  );
}
