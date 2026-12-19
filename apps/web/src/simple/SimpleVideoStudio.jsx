import { SourcePrecisionField } from "../components/generationStudio.jsx";
import React, { useEffect, useMemo, useRef, useState } from "react";
import { Icon } from "../components/Icons.jsx";
import { useAppContext } from "../context/AppContext.js";
import { PromptBuilderButton } from "../screens/promptBuilder/PromptBuilderButton.jsx";
import { applyBuiltPrompt } from "../screens/promptBuilder/returnPrompt.js";
import {
  promptBuilderSupportsModel,
  usePromptBuilderLaunch,
  usePromptBuilderReturn,
  usePromptBuilderStudioLaunch,
} from "../screens/promptBuilder/usePromptBuilderLaunch.js";
import { usePortableFeedback } from "../hooks/usePortableFeedback.js";
import { isPromptBatchResult, portableBatchRefusal, promptBatchLaunch, usePromptBatchRun } from "../hooks/usePromptBatchRun.js";
import { PromptBatchStatus } from "../components/PromptBatchStatus.jsx";
import { portableFeedbackBlocks, portableFeedbackStatus } from "../portableFeedbackState.js";
import { videoModelServesMode, wanPairedLoraAvailable } from "../modelEligibility.js";
import { buildSimpleVideoRequest } from "./simpleJobs.js";
import { describeResolution, resolutionSummary } from "./aspect.js";
import { preferredDuration, preferredVideoResolution } from "../studioDefaults.js";
import { useSimpleRefine } from "./useSimpleRefine.js";
import { formatDurationSeconds, videoResolutionOptions } from "../videoModelLimits.js";
import { ModelAttribution } from "../components/ModelAttribution.jsx";
import { useSimpleUi } from "./SimpleUiContext.js";
import { useStudioState } from "./useStudioState.js";
import { useSimpleLoras } from "./useSimpleLoras.js";
import { SimpleLoraField, promptWithKeyword } from "./SimpleLoraField.jsx";
import { SimpleLoraSheet } from "./SimpleLoraSheet.jsx";
import {
  Chips,
  ModelDescription,
  RefinePanel,
  ReferenceTile,
  SheetSelect,
  StudioResults,
  StudioRunStatus,
  StyleStrip,
  jobIsRunning,
  newestLocalJob,
} from "./studioParts.jsx";
import { GeneratedOptionPanel } from "../optionPanels/GeneratedOptionPanel.jsx";
import { HelpLink } from "../help/HelpLink.jsx";
import { useHelpSubView } from "../help/useHelpSubView.js";
import { simpleVideoHelp } from "./simpleVideo.help.js";
import { SIMPLE_VIDEO_OPTION_REGISTRY } from "../optionPanels/simpleSchema.js";
import { buildOptionContext } from "../optionPanels/predicates.js";

// The open sheet's help report (SW-7500). A sheet mounts it while open, so the report lasts
// exactly as long as the sheet.
function SheetHelpReport({ sheet }) {
  useHelpSubView(simpleVideoHelp, { sheet });
  return null;
}

// The settings row's two sheets: Size & aspect carries a title, the model picker does not.
function VideoSheetSelect(props) {
  return <SheetSelect {...props} report={<SheetHelpReport sheet={props.title === "Size & aspect" ? "size" : "model"} />} />;
}

const SIMPLE_VIDEO_COMPONENTS = Object.freeze({ Chips, SheetSelect: VideoSheetSelect });

// Simple Video Studio (design handoff): the Image pattern with Duration in place of
// Variations, one full-width reference-image tile, and a single 16:9 result.
//
// Only the two headline modes are exposed — Text → Video and Image → Video. The other
// video modes the full studio offers (extend, bridge, replace-person, …)
// stay in the advanced workspace by design; this is the "reduced surface", and the
// switch to Advanced is one click away in the sidebar.

const DEFAULT_DURATIONS = [3, 5, 8, 10];
const DEFAULT_RESOLUTIONS = ["1280x720", "720x1280", "720x720", "854x480"];
// Context, not a warning (design handoff): the pairing is how the model works, not something
// the user got wrong, so it reads as a hint line rather than a bordered notice.
const MOE_LORA_HINT =
  "Wan 2.2 A14B LoRAs are trained as a high/low-noise pair — selecting one loads both experts.";

export function SimpleVideoStudio() {
  const {
    videoModels = [],
    macCapabilities,
    createVideoJob,
    rememberLocalGenerationJob,
    videoLocalJobs = [],
    assets = [],
    assetCatalogComplete = true,
    recentImageAssets = [],
    loras = [],
    jobs = [],
    activeProject,
    backgroundVideoBatch,
    openPromptBuilder,
    releasePromptBuilder,
    studioLaunch,
  } = useAppContext();
  const { openSheet, closeSheet, openGuide, toast } = useSimpleUi();
  const refine = useSimpleRefine("video");

  // Sticky across navigation — see the same block in SimpleImageStudio.
  const [mode, setMode] = useStudioState("video", "mode", "text_to_video");
  const [prompt, setPrompt] = useStudioState("video", "prompt", "");
  const [model, setModel] = useStudioState("video", "model", "");
  const [resolution, setResolution] = useStudioState("video", "resolution", "");
  const [duration, setDuration] = useStudioState("video", "duration", 5);
  const [styleId, setStyleId] = useStudioState("video", "styleId", null);
  const [sourceAssetId, setSourceAssetId] = useStudioState("video", "sourceAssetId", null);
  const [lastFrameAssetId, setLastFrameAssetId] = useStudioState("video", "lastFrameAssetId", null);
  const [refineOpen, setRefineOpen] = useStudioState("video", "refineOpen", false);
  const [submitting, setSubmitting] = useState(false);
  // The help icon opens the open Refine panel's section, else the mode tab's (SW-7500).
  useHelpSubView(simpleVideoHelp, { panel: refineOpen ? "refine" : null, mode });

  const models = useMemo(
    () => videoModels.filter((entry) => videoModelServesMode(entry, mode, macCapabilities)),
    [videoModels, mode, macCapabilities],
  );
  const selectedModel = useMemo(
    () => models.find((entry) => entry.id === model) ?? null,
    [models, model],
  );

  useEffect(() => {
    if (models.length && !models.some((entry) => entry.id === model)) {
      setModel(models[0].id);
    }
  }, [models, model, setModel]);

  // SW-7473: the full-window Prompt Builder writes into this prompt box — see the same block in
  // SimpleImageStudio. Simple Video has no negative prompt box, so a result's negative phrases are
  // not used here. SW-7479: a Batch Roulette list runs as a batch through the same background video
  // batch as the Advanced studio (`promptBatch`, below); Generate saves no prompt batch.
  const launchPromptBuilder = usePromptBuilderLaunch({ openPromptBuilder, releasePromptBuilder });
  const applyPromptBuilderResult = (result) => {
    if (isPromptBatchResult(result)) return promptBatch.queue(result);
    const { prompt: built, format, mode: returnMode } = result;
    setPrompt((current) => applyBuiltPrompt(current, built, returnMode, format));
  };
  const onPromptBuilderReturn = usePromptBuilderReturn(applyPromptBuilderResult);
  const onOpenPromptBuilder = launchPromptBuilder && promptBuilderSupportsModel(selectedModel)
    ? () => launchPromptBuilder({
      studio: "video",
      studioLabel: "Video Studio",
      model: selectedModel,
      onReturn: onPromptBuilderReturn,
      ...promptBatchLaunch(portableBatchRefusal(portableFeedback)),
    })
    : null;
  usePromptBuilderStudioLaunch(studioLaunch, "video", ({ model: launchModel, result }) => {
    if (launchModel) setModel(launchModel);
    applyPromptBuilderResult(result);
  });

  const resolutions = useMemo(
    () => videoResolutionOptions(selectedModel, DEFAULT_RESOLUTIONS),
    [selectedModel],
  );
  const durations = selectedModel?.limits?.durations?.length
    ? selectedModel.limits.durations
    : DEFAULT_DURATIONS;

  // Both seeds read the model's DECLARED default rather than `limits.*[0]`, which is only
  // the first ALLOWED value. For nearly every shipped video model they differ — LTX-2.3
  // declares 6s but lists 4s first; Wan 2.2 A14B declares 1280×720 but lists 832×480 first —
  // so [0] silently started a Simple run shorter and smaller than the same model in the full
  // workspace.
  // Both effects guard on a RESOLVED model (mirrors ImageStudio's sc-11962 guard): before the
  // catalog lands these lists are the generic fallbacks, and seeding from them locks in a
  // value the model also happens to allow — after which the model's own declared default is
  // never applied.
  useEffect(() => {
    if (!selectedModel) {
      return;
    }
    if (resolutions.length && !resolutions.includes(resolution)) {
      setResolution(preferredVideoResolution(selectedModel, resolutions));
    }
  }, [resolutions, resolution, selectedModel, setResolution]);

  useEffect(() => {
    if (!selectedModel) {
      return;
    }
    if (durations.length && !durations.includes(duration)) {
      setDuration(preferredDuration(selectedModel, durations));
    }
  }, [durations, duration, selectedModel, setDuration]);

  // Resolved against the FULL catalog rather than the picker's recent-20 list. That list is
  // what the PICKER offers; a source restored from a previous session can have aged out of it
  // while the asset is still perfectly valid, and resolving against it would blank the tile
  // (and, below, wrongly prune the id).
  const sourceAsset = useMemo(
    () => assets.find((asset) => asset.id === sourceAssetId) ?? null,
    [assets, sourceAssetId],
  );

  // Same one-shot validation as the Image studio: a restored source can name an asset the
  // user has since deleted, and `needsSource` reads the id — so without this, Image→Video
  // stays submittable with a reference that no longer exists. Guarded on a LOADED catalog.
  const restoredSourceValidated = useRef(false);
  useEffect(() => {
    // ...and on the WHOLE catalog: a Library slice still being widened would drop a restored
    // Character Studio source as missing.
    if (restoredSourceValidated.current || !assets.length || !assetCatalogComplete) {
      return;
    }
    restoredSourceValidated.current = true;
    setSourceAssetId((current) =>
      current && !assets.some((asset) => asset.id === current) ? null : current,
    );
  }, [assetCatalogComplete, assets, setSourceAssetId]);

  // User-picked LoRAs (epic 15404) — same hook, same eligibility and cap as the Image studio;
  // the video lane just has no auto-applied managed LoRA to exclude.
  const lora = useSimpleLoras({ loras, selectedModel, jobs, scope: "video", mode });
  const openLoraPicker = () =>
    openSheet({
      title: "Add LoRA",
      report: <SheetHelpReport sheet="lora" />,
      body: (
        <SimpleLoraSheet
          atLimit={lora.atLimit}
          excludeIds={lora.selectedLoraIds}
          onAdd={(picked) => {
            lora.addLora(picked);
            closeSheet();
          }}
          onImportQueued={lora.noteImportJob}
          selectedModel={lora.loraModel}
        />
      ),
    });

  const latestJob = newestLocalJob(videoLocalJobs);
  const busy = submitting || jobIsRunning(latestJob);
  const promptless = selectedModel?.promptless === true;
  const supportsLastFrame = selectedModel?.supportsLastOnlyImageToVideo === true && mode === "image_to_video";
  const needsSource = mode === "image_to_video" && !sourceAssetId && !(supportsLastFrame && lastFrameAssetId);
  const canGenerate =
    (promptless || Boolean(prompt.trim())) && Boolean(model) && Boolean(resolution) && !busy && !needsSource;
  const portableDraft = buildSimpleVideoRequest({
    prompt: prompt.trim(), mode, model, resolution, duration, styleId,
    sourceAssetId, lastFrameAssetId, selectedModel, loras: lora.serializedLoras,
  });
  const portableFeedback = usePortableFeedback("video", portableDraft, selectedModel, Boolean(selectedModel && (promptless || prompt.trim())));
  const portableRefusal = portableFeedback?.state === "invalid" ? portableFeedback.refusal : null;
  // SW-7479 (E18): one video job per Batch Roulette prompt, with this studio's model, size, duration,
  // style, reference frames and LoRAs. The same gates as Generate, short of the prompt box.
  const promptBatch = usePromptBatchRun({
    controller: backgroundVideoBatch,
    activeProject,
    settledKey: model,
    portable: portableFeedback,
    prepare: ({ prompts }) => {
      if (!model || !resolution) return { error: "choose a model and a size first." };
      if (needsSource) return { error: "attach a start frame to render Image → Video clips." };
      const requests = prompts.map((entry) => buildSimpleVideoRequest({
        prompt: entry.prompt.trim(), mode, model, resolution, duration, styleId,
        sourceAssetId, lastFrameAssetId, selectedModel, loras: lora.serializedLoras,
      }));
      if (requests.some((request) => !request)) return { error: "that resolution isn’t valid." };
      return { requests, renders: requests.length, createJob: createVideoJob, fallbackError: "Could not enqueue video job.", kind: "video" };
    },
  });

  async function generate() {
    if (!canGenerate || portableFeedbackBlocks(portableFeedback)) {
      return;
    }
    if (!activeProject) {
      toast("Create or open a workspace first");
      return;
    }
    setSubmitting(true);
    try {
      const request = portableDraft;
      if (!request) {
        toast("That resolution isn’t valid");
        return;
      }
      const job = await createVideoJob(request);
      if (job) {
        rememberLocalGenerationJob?.("video", job);
      }
    } finally {
      setSubmitting(false);
    }
  }

  async function runRefine() {
    const rewritten = await refine.run({
      prompt,
      modelId: model,
      guidePath: selectedModel?.ui?.promptGuide?.path ?? "/prompt-guides/generic-video.md",
    });
    if (rewritten) {
      setPrompt(rewritten);
      setRefineOpen(false);
    }
  }

  const resolutionText = resolution ? resolutionSummary(resolution) : "—";
  const optionContext = buildOptionContext({
    operation: mode,
    model: selectedModel ?? { type: "video" },
  });

  const settingsRowItems = [
    {
      id: "video.model",
      skipPredicate: true,
      binding: {
        renderer: "sheetSelect",
        onChange: setModel,
        options: models.map((entry) => ({
          value: entry.id,
          label: entry.name ?? entry.id,
          active: entry.id === model,
        })),
        value: selectedModel?.name ?? selectedModel?.id ?? "No video model installed",
      },
    },
    {
      key: "video-model-meta",
      render: () => (
        <>
          {/* Licence-required attribution (sc-17227 §IV.2, sc-17161). Simple is an alternative
              shell, not a subset view, so a licence obligation discharged only in Advanced would
              be undischarged for every Simple user. */}
          {models.length ? null : (
            <HelpLink anchor="video-studio-needs-a-video-model" topic="video-studio">How to add a video model</HelpLink>
          )}
          <ModelAttribution model={selectedModel} />
          {/* sc-17162 — the model's own `ui.description`, which until now rendered ONLY on the
              advanced Models screen. For MiniMax-H3 that string is the withheld-component
              disclosure (not the hosted Hailuo product, 2K unreachable, dense attention ⇒ a ~2
              hour render at full canvas), so a Simple user picked the model on its name alone.
              Below the attribution, which is a licence obligation and outranks it. */}
          <ModelDescription model={selectedModel} />
          <SourcePrecisionField model={selectedModel} className="su-field" labelClassName="su-field-label" />
        </>
      ),
    },
    {
      id: "advanced.resolution",
      skipPredicate: true,
      binding: {
        renderer: "sheetSelect",
        kind: "grid",
        title: "Size & aspect",
        onChange: setResolution,
        options: resolutions.map((option) => ({
          value: option,
          ...describeResolution(option),
          active: option === resolution,
        })),
        value: resolutionText,
      },
    },
  ];

  const settingsBarItems = [
    {
      key: "settings-row",
      render: () => (
        <GeneratedOptionPanel
          className="su-settings-row"
          components={SIMPLE_VIDEO_COMPONENTS}
          context={optionContext}
          items={settingsRowItems}
          registry={SIMPLE_VIDEO_OPTION_REGISTRY}
        />
      ),
    },
    /* Labels are rounded to 2dp; the VALUE stays the model's exact declared number, which
       the enqueue gate matches against `limits.durations`. MiniMax-H3's rungs are frame
       counts over 24 and render raw as "5.1667s" / "10.8333s" on a chip. */
    {
      id: "video.duration",
      skipPredicate: true,
      binding: {
        renderer: "chips",
        onChange: setDuration,
        options: durations.map((value) => ({ value, label: `${formatDurationSeconds(value)}s` })),
        value: duration,
        /* sc-17162 — `ui.durationHint` had exactly ONE reader (`VideoStudio.jsx` helper copy), so
           every Simple user got the duration chips with none of the copy explaining them. Simple is
           an alternative shell, not a subset view: the same argument that put the licence
           attribution here applies to a caveat a user needs BEFORE they pick a length. MiniMax-H3's
           hint is where "15s is refused rather than shortened" and the canvas-dominated cost story
           are told, and a Simple user who never opens Advanced would otherwise meet the refusal as
           a failed submit. `Chips` exposes no hint slot, so this is a sibling paragraph rather than
           a prop. Read off the selected model, so every model with a hint gets one. */
        after: selectedModel?.ui?.durationHint ? (
          <p className="su-duration-hint">{selectedModel.ui.durationHint}</p>
        ) : null,
      },
    },
    {
      key: "simple-video-loras",
      render: () => (
        <SimpleLoraField
          atLimit={lora.atLimit}
          availableLoras={lora.availableLoras}
          effectiveLoraWeight={lora.effectiveLoraWeight}
          hint={wanPairedLoraAvailable(selectedModel) ? MOE_LORA_HINT : null}
          onAddKeyword={(keyword) => setPrompt((current) => promptWithKeyword(current, keyword))}
          onOpenPicker={openLoraPicker}
          onRemove={lora.removeLora}
          onWeightChange={lora.setLoraWeight}
          pendingImports={lora.pendingImports}
          selectedLoras={lora.selectedLoras}
          selectedModel={selectedModel}
        />
      ),
    },
  ];

  return (
    <div className="su-screen">
      <div className="su-tabs" role="tablist">
        <button
          aria-selected={mode === "text_to_video"}
          className={mode === "text_to_video" ? "su-tab active" : "su-tab"}
          onClick={() => setMode("text_to_video")}
          role="tab"
          type="button"
        >
          Text&nbsp;→&nbsp;Video
        </button>
        <button
          aria-selected={mode === "image_to_video"}
          className={mode === "image_to_video" ? "su-tab active" : "su-tab"}
          onClick={() => setMode("image_to_video")}
          role="tab"
          type="button"
        >
          Image&nbsp;→&nbsp;Video
        </button>
      </div>

      <div>
        <div className="su-prompt-head">
          <label className="su-field-label" htmlFor="su-video-prompt">
            Prompt
          </label>
          {/* Video keeps ONE full-width Reference tile (design), so Refine rides here as a
              pill beside the guide rather than as a second tile. */}
          <span className="su-pill-row">
            {onOpenPromptBuilder ? (
              <PromptBuilderButton className="su-pill-btn" iconSize={13} onClick={onOpenPromptBuilder} />
            ) : null}
            <button
              aria-expanded={refineOpen}
              className={refineOpen ? "su-pill-btn active" : "su-pill-btn"}
              onClick={() => {
                refine.reset();
                setRefineOpen((open) => !open);
              }}
              type="button"
            >
              <Icon.Sparkle size={13} />
              Refine
            </button>
            <button className="su-pill-btn" onClick={() => openGuide({ report: <SheetHelpReport sheet="guide" /> })} type="button">
              <Icon.Book size={13} />
              Prompt guide
            </button>
          </span>
        </div>
        <textarea
          className="su-textarea su-textarea--short"
          id="su-video-prompt"
          onChange={(event) => setPrompt(event.target.value)}
          placeholder="Describe the shot…"
          value={prompt}
        />
        {refineOpen ? (
          <RefinePanel
            blurb="Expand this into a detailed motion description."
            busy={refine.busy}
            error={refine.error}
            modelMissing={refine.modelMissing}
            onDownloadModel={refine.downloadModel}
            onRun={runRefine}
          />
        ) : null}
      </div>

      {/* Image → Video only (SW-7506): a Text → Video request carries no image, so the tab offers
          no reference to attach. */}
      {mode === "image_to_video" ? (
        <div className="su-tiles su-tiles--single">
          <ReferenceTile
            asset={sourceAsset}
            assets={recentImageAssets}
            hint={supportsLastFrame ? "Choose a first frame, a last frame, or both" : "Required for Image → Video"}
            label="Reference image"
            onChange={setSourceAssetId}
            required={!supportsLastFrame}
          />
          {supportsLastFrame ? (
            <ReferenceTile
              asset={assets.find((asset) => asset.id === lastFrameAssetId) ?? null}
              assets={recentImageAssets}
              hint="Choose a first frame, a last frame, or both"
              label="Last frame"
              onChange={setLastFrameAssetId}
            />
          ) : null}
        </div>
      ) : null}

      <GeneratedOptionPanel
        className="su-settings-bar"
        components={SIMPLE_VIDEO_COMPONENTS}
        context={optionContext}
        items={settingsBarItems}
        registry={SIMPLE_VIDEO_OPTION_REGISTRY}
      />

      <StyleStrip onChange={setStyleId} value={styleId} />

      <button
        className={busy ? "su-generate busy" : "su-generate"}
        disabled={!canGenerate || portableFeedbackBlocks(portableFeedback)}
        onClick={generate}
        type="button"
      >
        {busy ? <span aria-hidden="true" className="su-spinner" /> : null}
        {busy ? "Rendering…" : "Generate video"}
      </button>
      {portableRefusal ? <p className="su-error" role="alert">{portableRefusal.detail}</p> : null}
      {portableFeedbackStatus(portableFeedback) ? <p role="status">{portableFeedbackStatus(portableFeedback)}</p> : null}
      {needsSource ? (
        <p className="su-empty">
          Attach a start frame to render an Image → Video clip.{" "}
          <HelpLink anchor="simple-image--video" topic="video-studio" />
        </p>
      ) : null}
      <PromptBatchStatus batch={promptBatch} noun="videos" />

      {/* Live run strip: progress + Cancel + the outcome, right under Generate. */}
      <StudioRunStatus job={latestJob} />

      <StudioResults
        assets={assets}
        columns={1}
        job={latestJob}
        meta={
          selectedModel
            ? `${selectedModel.name ?? selectedModel.id} · ${duration}s · ${describeResolution(resolution).sub}`
            : null
        }
        type="video"
        wide
      />
    </div>
  );
}
