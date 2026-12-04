import React, { useEffect, useState } from "react";
import { PoseLibraryPicker } from "./PoseLibraryPicker.jsx";
import { ImageEditSourcePickerField } from "./AssetPicker.jsx";
import { ControlOverlayPicker } from "./ControlOverlayPicker.jsx";
import {
  GeneratedOptionControl,
  GeneratedOptionDisclosure,
} from "../optionPanels/GeneratedOptionControl.jsx";
import { IMAGE_OPTION_REGISTRY } from "../optionPanels/imageSchema.js";
import {
  createPoseEditorRenderer,
  createStructuredRendererRegistry,
} from "../optionPanels/structuredRenderers.jsx";

const CONTROL_PANEL_RENDERERS = /*#__PURE__*/ createStructuredRendererRegistry({
  poseEditor: createPoseEditorRenderer(PoseLibraryPicker),
});
// UI-only carrier switch (chooses whether the uploaded asset populates `sourceAssetId`
// or `advanced.controlImage`); has no OptionSpec in `crates/sceneworks-options`.
const PASSTHROUGH_SPEC = {
  id: "control.passthrough",
  ui: { label: "Use this image as the control map directly (skip preprocessing)", renderer: "checkbox" },
};

// Strict-control panel for the text-to-image studios (epic 8236, sc-8245). One picker gated by the
// selected backbone's supported control modes (`ui.controlModes`, mirrored from the manifest /
// STRICT_CONTROL_ENGINES `supported_kinds`), plus the per-mode conditioning input and the control-scale
// slider. The parent owns all state and the request wiring; this component is presentational + controlled:
//
//   * Pose  → the existing PoseLibraryPicker (`ui.poseLibrary`); the parent maps the selected pose ids to
//     `advanced.poses` exactly as the InstantID pose flow does — this never reinvents it.
//   * Canny / depth → a generic control-image upload (the reused ImageEditSourcePickerField, which already
//     supports upload via `importAsset`) plus a preprocess-vs-use-as-is toggle:
//       - preprocess (derive): the worker auto-derives the canny/depth map FROM the uploaded image; the
//         parent sends the asset id as the request `sourceAssetId`.
//       - use-as-is (passthrough): the user-supplied map is fed verbatim; the parent sends the asset id as
//         `advanced.controlImage`.
//     The toggle only changes WHICH request field carries the asset id (see ImageStudio.submit), matching
//     the worker's strict_control.rs distinction (resolve_user_control_map vs resolve_control_source).
//   * Control scale → a slider bound to `controlScale` (range/default from `ui.controlScale`), sent as
//     `advanced.controlScale`.
//
// `supportedModes` is the canonical-ordered, gated list (modelEligibility.supportedControlModes). When it
// is empty the parent hides the panel entirely; this component assumes at least one mode.
const MODE_LABELS = { pose: "Pose", canny: "Canny", depth: "Depth" };

export function ControlPanel({
  supportedModes,
  controlMode,
  onControlModeChange,
  // Pose
  selectedPoseIds,
  onTogglePose,
  onClearPoses,
  loadUserPoses,
  extraPoses,
  preferredPoseCategory,
  revealPoseLibraryToken,
  poseReplayOpen,
  poseBlockText,
  // Trained ControlNet overlay selection (sc-10165 B4). `controlOverlayBaseModel` is the backbone id
  // whose pose control rides a REGISTERED overlay (e.g. `krea_2_turbo`); `null` for the Fun-Union
  // backbones that carry built-in control weights (no overlay picker). The picker self-fetches its list.
  controlOverlayBaseModel,
  selectedOverlayId,
  onOverlayChange,
  // Canny / depth control image
  controlImageAssetId,
  onControlImageChange,
  controlImagePassthrough,
  onControlImagePassthroughChange,
  controlImageAssets,
  importAsset,
  projectId,
  characters,
  // Control scale
  controlScaleConfig,
  controlScale,
  onControlScaleChange,
  // `embedded`: render the body only, without the collapsible disclosure — for a host that owns
  // the reveal itself (Image Studio's "Structure" prompt tool). The reveal props are then unused.
  embedded = false,
}) {
  const modes = Array.isArray(supportedModes) ? supportedModes : [];
  // Collapsed by default (this is a large, optional section on an already-busy page); the user opts
  // in when they want to lock structure. The whole body — mode tabs, overlay selector, pose picker,
  // control-strength slider — folds under the app's ONE canonical disclosure (studio-cleanup sc-15369;
  // the bespoke `.control-panel-toggle` header it used to draw is gone). Local-only state, matching
  // Advanced, which doesn't persist either.
  const [open, setOpen] = useState(false);
  useEffect(() => {
    if (revealPoseLibraryToken) {
      setOpen(true);
    } else if (poseReplayOpen === false) {
      setOpen(false);
    }
  }, [revealPoseLibraryToken, poseReplayOpen]);
  if (!modes.length) {
    return null;
  }
  const activeMode = modes.includes(controlMode) ? controlMode : modes[0];
  const scaleCfg = controlScaleConfig ?? {};

  const body = (
    <>
      <p className="control-panel-desc">
        Lock the output's pose, edges, or depth to a reference.
      </p>
      <div
        className="control-mode-tabs"
        role="tablist"
        aria-label="Control type"
      >
        {modes.map((mode) => (
          <button
            aria-pressed={mode === activeMode}
            className={
              mode === activeMode
                ? "control-mode-tab active"
                : "control-mode-tab"
            }
            key={mode}
            onClick={() => onControlModeChange?.(mode)}
            role="tab"
            type="button"
          >
            {MODE_LABELS[mode] ?? mode}
          </button>
        ))}
      </div>

      {activeMode === "pose" ? (
        poseBlockText ? (
          <p className="mac-gating-note">{poseBlockText}</p>
        ) : (
          <div className="control-pose-section">
            {controlOverlayBaseModel ? (
              <ControlOverlayPicker
                baseModel={controlOverlayBaseModel}
                onOverlayChange={onOverlayChange}
                selectedOverlayId={selectedOverlayId}
              />
            ) : null}
            <GeneratedOptionControl
              binding={{
                categoryFilter: true,
                extraPoses,
                loadUserPoses,
                onClear: onClearPoses,
                onToggle: onTogglePose,
                preferredCategory: preferredPoseCategory,
                selectedIds: selectedPoseIds,
              }}
              customRenderers={CONTROL_PANEL_RENDERERS}
              spec={IMAGE_OPTION_REGISTRY.require("advanced.poses")}
            />
            <p className="muted">
              Selecting poses generates one image per pose (overrides
              Variations).
            </p>
          </div>
        )
      ) : (
        <div className="control-image-section">
          <ImageEditSourcePickerField
            assets={controlImageAssets}
            buttonLabel="Select image"
            characters={characters}
            clearable
            emptyLabel={`No ${activeMode} control image selected`}
            importAsset={importAsset}
            label={
              activeMode === "canny" ? "Edge/canny source" : "Depth source"
            }
            onChange={onControlImageChange}
            projectId={projectId}
            value={controlImageAssetId}
          />
          <GeneratedOptionControl
            binding={{
              value: Boolean(controlImagePassthrough),
              onChange: (checked) => onControlImagePassthroughChange?.(checked),
            }}
            spec={PASSTHROUGH_SPEC}
          />
          <p className="muted">
            {controlImagePassthrough
              ? `Your image is fed in verbatim as the ${activeMode} map — supply an already-prepared ${activeMode} map.`
              : `The worker auto-derives the ${activeMode} map from your image before generating.`}
          </p>
        </div>
      )}

      <GeneratedOptionControl
        binding={{
          className: "reference-strength control-scale",
          label: scaleCfg.label,
          min: scaleCfg.min,
          max: scaleCfg.max,
          step: scaleCfg.step,
          parse: Number,
          value: controlScale,
          onChange: (value) => onControlScaleChange?.(value),
          valueDisplay: Number(controlScale).toFixed(2),
        }}
        spec={IMAGE_OPTION_REGISTRY.require("advanced.controlScale")}
      />
    </>
  );

  if (embedded) {
    return <div className="control-panel control-panel-embedded">{body}</div>;
  }
  return (
    <GeneratedOptionDisclosure
      className="control-panel"
      hint="lock pose, edges, or depth to a reference"
      label="Structure control"
      onToggle={() => setOpen((prev) => !prev)}
      open={open}
      variant="section"
    >
      {body}
    </GeneratedOptionDisclosure>
  );
}
