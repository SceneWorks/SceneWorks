import { LOOP_UTILITY_NAME, loopTierInstalled, loopUtilityTier } from "../loopUtility.js";
import { LoopUtilityTier } from "./LoopUtilityTier.jsx";
import { PromptContentOptions } from "./PromptContentOptions.jsx";
import { describerChoice, installedDescriberTiers, parseDescriberChoice, TIERED_DESCRIBERS } from "../tieredDescribers.js";
import { useAppContextOptional } from "../context/AppContext.js";
// Shared reference-image → prompt picker (epic 8203, sc-8208).
//
// Factored out of StructuredPromptBuilder so BOTH reference-image flows share one
// component:
//   * Ideogram 4 (structuredPrompt): reference image → editable JSON caption (epic 8102).
//   * Every other text-to-image model: reference image → plain-text description (prose or
//     booru tags) that fills the prompt textarea (epic 8203).
//
// The component owns the picker UI, the selected-asset state, the busy/error state, the
// auto-preset-resolution probe (sc-8109), and the ModelAvailabilityGate (sc-8110) that
// offers the vision-captioner download when it is missing. It is format-agnostic: the
// parent supplies `onCaption(assetId)` (run the job + parse) and `onApply(result)` (apply
// the result to its own state). C1: the image is captioning-only — never sent to generation.

import React, { useState } from "react";
import { ImageEditSourcePickerField } from "./AssetPicker.jsx";
import { ModelAvailabilityGate } from "./ModelAvailabilityGate.jsx";
import { useReferenceAspectSnap } from "../hooks/useReferenceAspectSnap.js";

export default function ReferenceCaptionPicker({
  // Run the vision job for the picked asset and resolve to a result (the parent parses:
  // a caption object for Ideogram, the raw prose/tags string for describe). A falsy result
  // means the reply was not usable.
  onCaption,
  // Apply a truthy result to the parent's state (inject the caption / fill the prompt).
  onApply,
  // sc-8109 seam: invoked with the uploaded image's natural (width, height) so the parent
  // can auto-preset the generation resolution to the nearest aspect.
  onReferenceImageLoaded,
  // The parent's resolution-option set as a VALUE (sc-18255) — see useReferenceAspectSnap. Snapping
  // is deduped per (reference, snapKey) pair so an asset-list refresh cannot re-snap over an Aspect
  // the user has since chosen, while a real option-set change still re-snaps.
  referenceSnapKey = "",
  referenceAssets = [],
  referenceCharacters = [],
  importAsset,
  projectId,
  // Copy that differs between the JSON (Ideogram) and prose/tags surfaces.
  hint,
  buttonLabel = "✨ Generate from image",
  busyLabel = "Working…",
  emptyMessage = "The image didn’t produce a usable result. Try another reference.",
  errorFallback = "Could not process the image.",
  gateTitle = "Reference-image captioning needs a model",
  gateDescription = "Download the vision captioner to turn a reference image into a prompt. It runs locally on the native worker; the image is only used to write the prompt.",
  // Reference-image caption gate (sc-8110).
  visionCaptionReady = true,
  loopModel,
  // The catalog entries the tiered describers' installed tiers are read from; the app's by default.
  models: suppliedModels,
  visionCaptionOffers = [],
  visionCaptionDownloadJobs = [],
  onDownloadModel,
  onOpenModels,
  onOpenQueue,
  onCancelJob,
  // Multi-image "mood board" (epic 8588, sc-8595): when true, an additional multi-select gallery lets the
  // user add MORE reference images beyond the primary. `onCaption` is then called with the FULL array of
  // ids ([primary, ...extras]) and the worker synthesizes ONE prompt/caption from the shared aesthetic. A
  // single reference (no extras) still calls `onCaption` with the plain id string — so describe/Ideogram
  // consumers that don't opt in are byte-unaffected. `moodBoardMax` bounds the board (server also caps).
  showMoodBoard = false,
  moodBoardMax = 6,
  showPromptOptions = false,
}) {
  const [referenceAssetId, setReferenceAssetId] = useState("");
  const [moodBoardIds, setMoodBoardIds] = useState([]);
  const [busy, setBusy] = useState(false);
  const app = useAppContextOptional();
  const models = suppliedModels ?? app?.models;
  // One option per installed tier of each tiered describer.
  const tieredOptions = showPromptOptions
    ? TIERED_DESCRIBERS.flatMap((describer) =>
      installedDescriberTiers(describer, models?.find((entry) => entry.id === describer.id))
        .map(([tier, label]) => ({ value: describerChoice(describer, tier), label: `${describer.name} — ${label}` })))
    : [];
  const [sourceChoice, setSourceChoice] = useState("default");
  const useLoop = sourceChoice === "loop";
  const tieredChoice = parseDescriberChoice(sourceChoice);
  const [loopVariant, setLoopVariant] = useState(null);
  const selectedTier = loopUtilityTier(loopModel, loopVariant);
  const selectedReady = tieredChoice ? tieredOptions.some((option) => option.value === sourceChoice) : useLoop ? loopTierInstalled(loopModel, selectedTier) : visionCaptionReady;
  const [error, setError] = useState("");
  const [promptExclusions, setPromptExclusions] = useState([]);

  // The extra mood-board picks, minus the primary (it is already the first image) and capped. This is
  // what actually augments the describe call; `referenceAssetId` stays the primary reference.
  const moodBoardExtras = moodBoardIds
    .filter((id) => id && id !== referenceAssetId)
    .slice(0, Math.max(0, moodBoardMax - 1));

  function handleReferenceChange(assetId) {
    setReferenceAssetId(assetId);
    setError("");
  }

  // Run the auto-preset from an effect on the SELECTED id rather than the picker's onChange: a freshly
  // imported/dragged reference lands in `referenceAssets` a render AFTER its id is set, so the
  // onChange-time `find` missed it and the Aspect stayed at the 1:1 default (sc-8220). The hook keys
  // on both the id and the list so it re-runs once the asset resolves — covering select / import /
  // drag / character paths uniformly — while deduping per (reference, snapKey) pair so a plain
  // asset-list refresh cannot re-snap over the user's own Aspect pick (sc-18255).
  useReferenceAspectSnap({
    referenceId: referenceAssetId,
    assets: referenceAssets,
    onReferenceImageLoaded,
    snapKey: referenceSnapKey,
  });

  async function handleCaption() {
    if (typeof onCaption !== "function" || !referenceAssetId || busy || !selectedReady) return;
    setBusy(true);
    setError("");
    try {
      // A mood board sends the FULL ordered list ([primary, ...extras]); a lone reference keeps the
      // scalar id so consumers that never opted into `showMoodBoard` see the unchanged string contract.
      const arg = moodBoardExtras.length > 0
        ? [referenceAssetId, ...moodBoardExtras]
        : referenceAssetId;
      const result = tieredChoice
        ? await onCaption(arg, undefined, promptExclusions, { model: tieredChoice.describer.repo, variant: tieredChoice.tier })
        : showPromptOptions && promptExclusions.length
        ? await onCaption(arg, useLoop ? selectedTier : undefined, promptExclusions)
        : useLoop ? await onCaption(arg, selectedTier) : await onCaption(arg);
      if (result) {
        onApply(result);
      } else {
        setError(emptyMessage);
      }
    } catch (e) {
      setError(e?.message || errorFallback);
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="structured-reference">
      {loopModel || useLoop || tieredOptions.length || tieredChoice ? (
        <label>
          Caption model
          <select disabled={busy} value={sourceChoice} onChange={(event) => {
            setSourceChoice(event.target.value);
            setError("");
          }}>
            <option value="default">Vision Captioner (Qwen3-VL-8B)</option>
            {loopModel || useLoop ? <option value="loop">{LOOP_UTILITY_NAME}</option> : null}
            {tieredChoice && !selectedReady ? <option value={sourceChoice}>{tieredChoice.describer.name} {tieredChoice.tier} — not installed</option> : null}
            {tieredOptions.map(({ value, label }) => <option key={value} value={value}>{label}</option>)}
          </select>
        </label>
      ) : null}
      {tieredChoice && !selectedReady ? <p className="inline-warning" role="status">This {tieredChoice.describer.name} tier is no longer installed. Choose an installed tier or install it in the Model Manager.</p> : null}
      {useLoop ? (
        <LoopUtilityTier model={loopModel} tier={selectedTier} disabled={busy}
          onChange={(tier) => { setLoopVariant(tier); setError(""); }} onDownload={onDownloadModel} />
      ) : null}
      <ModelAvailabilityGate
        ready={Boolean(tieredChoice) || useLoop || visionCaptionReady}
        title={gateTitle}
        description={gateDescription}
        offers={visionCaptionOffers}
        downloadJobs={visionCaptionDownloadJobs}
        onDownload={onDownloadModel}
        onOpenModels={onOpenModels}
        onOpenQueue={onOpenQueue}
        onCancelJob={onCancelJob}
      >
        {hint ? <p className="structured-hint">{hint}</p> : null}
        <ImageEditSourcePickerField
          assets={referenceAssets}
          buttonLabel="Select reference image"
          changeLabel="Change reference"
          characters={referenceCharacters}
          emptyLabel="No reference image selected"
          importAsset={importAsset}
          label="Reference image"
          onChange={handleReferenceChange}
          projectId={projectId}
          value={referenceAssetId}
        />
        {/* Mood board (epic 8588, sc-8595): add MORE reference images beyond the primary; the model
            synthesizes ONE prompt/caption from the aesthetic they share. Only once a primary is chosen
            (it is the first image). Both pickers share project assets, uploads, and characters.
            Capped at moodBoardMax − 1 extras; the server enforces the same ceiling. */}
        {selectedReady && (showMoodBoard || useLoop || tieredChoice) && referenceAssetId ? (
          <ImageEditSourcePickerField
            assets={referenceAssets.filter((asset) => asset.id !== referenceAssetId)}
            buttonLabel="Add mood-board images"
            changeLabel="Edit mood board"
            characters={referenceCharacters}
            emptyLabel="Add more images to blend their style (optional)"
            importAsset={importAsset}
            label="Mood board (optional)"
            multiple
            onChange={setMoodBoardIds}
            projectId={projectId}
            values={moodBoardExtras}
          />
        ) : null}
        {/* Describe → prompt (epic 8203): the vision captioner turns the picked reference (or the whole
            mood board) into prompt text. img2img reference-guidance is a SEPARATE prompt-tool tile now
            (sc-10195), so this component is purely describe + mood board. */}
        {showPromptOptions ? (
          <PromptContentOptions value={promptExclusions} onChange={setPromptExclusions} disabled={busy} />
        ) : null}
        {selectedReady ? (
          <button
            type="button"
            className="secondary-action"
            disabled={!referenceAssetId || busy}
            onClick={handleCaption}
          >
            {busy ? busyLabel : buttonLabel}
          </button>
        ) : null}
        {error ? (
          <p className="structured-error" role="alert">
            {error}
          </p>
        ) : null}
      </ModelAvailabilityGate>
    </div>
  );
}
