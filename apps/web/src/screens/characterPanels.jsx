import { portableFeedbackBlocks, portableFeedbackStatus } from "../portableFeedbackState.js";
import React from "react";
import { AssetBatchModal, AssetSelectionBar, useAssetBatch } from "../assetBatch.jsx";
import { assetMatchesSearch } from "../assetSearch.js";
import { assetMatchesCharacter, characterAssetIds } from "../characterMembership.js";
import { AssetPickerField, CharacterImportDialog } from "../components/AssetPicker.jsx";
import { AssetCard, EmptyTrashButton } from "../components/assetPanels.jsx";
import { AssetMedia } from "../components/assetMedia.jsx";
import { LikenessBadge } from "../components/LikenessBadge.jsx";
import { WorkerProgressCard } from "../components/WorkerProgressCard.jsx";
import { SourcePrecisionField } from "../components/generationStudio.jsx";
import { terminalStatuses } from "../jobTypes.js";
import { PoseLibraryPicker } from "../components/PoseLibraryPicker.jsx";
import { ControlOverlayPicker } from "../components/ControlOverlayPicker.jsx";
import { controlOverlayBaseModelFor } from "../modelEligibility.js";
import { LoraPickerField, useLoraSelection } from "../components/LoraPickerField.jsx";
import { LoraPickerList } from "../components/LoraPickerList.jsx";
import { StudioUpdateBadge, StudioUpdateNotice, updateOptionLabel } from "../components/StudioUpdateNotice.jsx";
import { CharacterAdvancedOptions, useCharacterAdvancedOptions } from "../components/CharacterAdvancedOptions.jsx";
import { KeypointCollectionField } from "../components/KeypointCollectionField.jsx";
import { usePoseLibrary, useUserPoseLoader } from "../poseLibrary.js";
import {
  LORA_WEIGHT_MAX,
  LORA_WEIGHT_MIN,
  LORA_WEIGHT_STEP,
  extractFamilies,
} from "../presetUtils.js";
import { resolveJobResultAssets } from "../jobResultAssets.js";
import { datasetCoverAsset } from "../training/datasetPaths.js";
import { ValidationSummary } from "../validation/Validation.jsx";
import { PromptBuilderButton } from "./promptBuilder/PromptBuilderButton.jsx";
import { applyBuiltPrompt, mergeNegativePhrases } from "./promptBuilder/returnPrompt.js";
import { promptBuilderSupportsModel, usePromptBuilderReturn } from "./promptBuilder/usePromptBuilderLaunch.js";
import { isPromptBatchResult, portableBatchRefusal, promptBatchLaunch, usePromptBatchRun } from "../hooks/usePromptBatchRun.js";
import { PromptBatchStatus } from "../components/PromptBatchStatus.jsx";
import { issue } from "../validation/issues.js";
import { usePortableFeedback } from "../hooks/usePortableFeedback.js";
import { GeneratedOptionControl } from "../optionPanels/GeneratedOptionControl.jsx";
import { GeneratedOptionPanel } from "../optionPanels/GeneratedOptionPanel.jsx";
import { CHARACTER_OPTION_REGISTRY } from "../optionPanels/characterSchema.js";
import { buildOptionContext } from "../optionPanels/predicates.js";
import { HelpLink } from "../help/HelpLink.jsx";
import { useHelpSubView } from "../help/useHelpSubView.js";
import { characterStudioHelp } from "./characterStudio.help.js";
import {
  createPoseEditorRenderer,
  createStructuredRendererRegistry,
} from "../optionPanels/structuredRenderers.jsx";

const CHARACTER_PANEL_CUSTOM_RENDERERS = createStructuredRendererRegistry({
  poseEditor: createPoseEditorRenderer(PoseLibraryPicker),
});

const CHARACTER_TEST_RESOLUTIONS = [
  { value: "768x768", label: "768 x 768" },
  { value: "1024x1024", label: "1024 x 1024" },
  { value: "1280x720", label: "1280 x 720" },
  { value: "720x1280", label: "720 x 1280" },
];

// Curated negative prompts seeded into the advanced panel for each Character
// Studio flow (sc-3857). These are the baseline the editable Negative prompt
// control starts from — the anti-`airbrushed/waxy/plastic/blurry` terms are what
// keep RealVisXL's photoreal output from going shiny/over-contrasty. Angle and
// pose differ: angle guards face framing (hat/hood/occluded face), pose guards
// the body (extra limbs/fingers, cropped/out-of-frame).
const ANGLE_SET_NEGATIVE_PROMPT =
  "hat, hood, hoodie, scarf, holding object, paper, hands near face, covering face, occluded face, cropped, " +
  "multiple people, plastic skin, airbrushed, cgi, 3d render, cartoon, anime, waxy, deformed, blurry";
const POSE_LIBRARY_NEGATIVE_PROMPT =
  "cropped, out of frame, multiple people, extra limbs, deformed hands, extra fingers, " +
  "plastic skin, airbrushed, cgi, 3d render, cartoon, anime, waxy, blurry";

// The fixed base render size for a Character angle/pose generation (the worker emits one image per
// angle/pose from this square base). Single source of truth so the PiD high-res heads-up (sc-10144)
// warns off the SAME base the job actually renders — at the default 4K PiD tier this super-resolves
// 4× to 4096², a multi-minute decode.
const CHARACTER_PANEL_BASE_DIMENSION = 1024;

// SW-7473: the Prompt Builder button under a Character Studio prompt box. The builder returns into
// `setPrompt` (Replace or Append); models the builder cannot write for get no button. SW-7474: a
// panel with a negative prompt box (Angles, Poses) passes `setNegativePrompt`, and the result's
// negative phrases are added to what the box holds (its seeded default or the user's text) in Replace
// and Append alike; the Test panel has none, so they are not used there.
// SW-7479: every panel here also runs a Batch Roulette list (`promptBatch`, usePromptBatchRun) with
// its own settings. Character Studio has no prompt-batch list, so Generate saves none; settings the
// panel option check refuses turn Generate off with that reason (`batchReason`).
function CharacterPromptBuilderAction({ launchPromptBuilder, model, setPrompt, setNegativePrompt = null, promptBatch, batchReason = "" }) {
  // The panel's newest batch run and negative box answer the return (usePromptBuilderReturn).
  const onReturn = usePromptBuilderReturn((result) => {
    if (isPromptBatchResult(result)) return promptBatch?.queue(result);
    const { prompt: built, negative, format, mode } = result;
    setPrompt((current) => applyBuiltPrompt(current, built, mode, format));
    if (negative && setNegativePrompt) setNegativePrompt((current) => mergeNegativePhrases(current, negative));
  });
  if (typeof launchPromptBuilder !== "function" || !promptBuilderSupportsModel(model)) return null;
  const open = () => launchPromptBuilder({
    studio: "character",
    studioLabel: "Character Studio",
    model,
    ...(promptBatch ? promptBatchLaunch(batchReason) : {}),
    onReturn,
  });
  return (
    <div className="detail-actions">
      <PromptBuilderButton className="secondary-action" onClick={open} />
    </div>
  );
}

// Resolve a character generation job's produced images from the full asset
// catalog. Using the catalog (not just latestAssets, which is the single most
// recent generation set) is what lets pose / angle previews stream in as each
// image is saved — otherwise a parallel job's newer generation set hides this
// job's partial outputs from latestAssets and nothing surfaces in the card.
//
// Catalog-only resolution (sc-8853, `mergeResultAssets: false`): an id not yet in
// the catalog is intentionally dropped rather than backfilled from an embedded
// result record, which is what keeps this streaming/partial-output behavior.
function jobImageAssets(job, assets) {
  return resolveJobResultAssets(job, assets, { type: "image", mergeResultAssets: false });
}

// True when the job was started from the Angle Set form (advanced.angleSet)
// rather than the Pose Library (advanced.poses). Keeps the two cards from
// stealing each other's jobs when both are visible for the same character.
function isAngleSetJob(job) {
  return job?.payload?.advanced?.angleSet === true;
}

function isPoseLibraryJob(job) {
  return Array.isArray(job?.payload?.advanced?.poses) && job.payload.advanced.poses.length > 0;
}

// Active jobs for a given character + form-kind predicate, with terminal jobs
// filtered out. Stack order: oldest-first (running run on top, queued runs
// follow in execution order), mirroring buildLocalJobStack in App.jsx so the
// Character Studio matches Image/Video Studio behavior.
function characterFormJobs(imageLocalJobs, characterId, predicate) {
  if (!characterId) return [];
  return (imageLocalJobs ?? [])
    .filter(
      (job) =>
        job?.payload?.characterId === characterId &&
        predicate(job) &&
        !terminalStatuses.has(job.status),
    )
    .sort((left, right) => (left.createdAt ?? "").localeCompare(right.createdAt ?? ""));
}

export function editableLora(link) {
  return {
    name: link?.name ?? "",
    triggerWords: (link?.triggerWords ?? []).join(", "),
    defaultWeight: link?.defaultWeight ?? 1.0,
    families: extractFamilies(link).join(", "),
    scope: link?.scope ?? "project",
  };
}

function summarizeCompatibility(item) {
  const values = extractFamilies(item);
  return values.length ? values.join(", ") : "Unspecified";
}

export function CharacterReferences({
  referenceCandidates,
  onGenerateFromReference,
  onPreview,
  referenceMessage,
  referenceAssetIds,
  removeCharacterReference,
  selectedCharacter,
  setReferenceAssetIds,
  submitReference,
  updateCharacterReference,
}) {
  // Fullscreen preview stays bound to this character's reference images.
  const referenceAssets = (selectedCharacter.references ?? [])
    .map((reference) => reference.asset)
    .filter(Boolean);
  return (
    <section className="character-section">
      <div className="section-heading">
        <p className="eyebrow">References</p>
        <h2>Approved set</h2>
      </div>
      <form className="inline-create asset-reference-create" onSubmit={submitReference}>
        {/* sc-6042: scoped to this character's assets (no category tabs). Import
            project/uploaded media into the character on the Assets tab to grow
            this set. */}
        <AssetPickerField
          assets={referenceCandidates}
          buttonLabel="Add image or frame"
          emptyLabel="No references selected"
          label="Reference assets"
          multiple
          onChange={setReferenceAssetIds}
          showCategories={false}
          values={referenceAssetIds}
        />
        <button disabled={!referenceAssetIds.length} type="submit">
          Add
        </button>
      </form>
      {referenceMessage ? <p className="inline-warning">{referenceMessage}</p> : null}
      <div className="character-reference-grid">
        {(selectedCharacter.references ?? []).map((reference) => (
          <article className={reference.approved ? "reference-card approved" : "reference-card"} key={reference.assetId}>
            <button className="reference-media" onClick={() => reference.asset && onPreview(reference.asset, referenceAssets)} type="button">
              {reference.asset ? <AssetMedia asset={reference.asset} /> : <span>Missing asset</span>}
            </button>
            <div>
              <strong>{reference.asset?.displayName ?? reference.assetId}</strong>
              <span>{reference.role}</span>
            </div>
            <div className="review-actions">
              <button
                className={reference.approved ? "active" : ""}
                onClick={() => updateCharacterReference(selectedCharacter.id, reference.assetId, { approved: !reference.approved })}
                type="button"
              >
                {reference.approved ? "Approved" : "Approve"}
              </button>
              {reference.approved && onGenerateFromReference ? (
                <button onClick={() => onGenerateFromReference(reference.assetId)} type="button">
                  Generate variations
                </button>
              ) : null}
              <button onClick={() => removeCharacterReference(selectedCharacter.id, reference.assetId)} type="button">
                Remove
              </button>
            </div>
          </article>
        ))}
        {selectedCharacter.references?.length ? null : (
          <div className="empty-panel compact-panel">
            No references. <HelpLink anchor="approved-set" topic="characters" />
          </div>
        )}
      </div>
    </section>
  );
}

export function CharacterLooks({
  approvedReferences,
  deleteCharacterLook,
  lookDraft,
  selectedCharacter,
  selectedReferenceIds,
  setLookDraft,
  setSelectedReferenceIds,
  setTestLookId,
  submitLook,
  updateCharacterLook,
}) {
  return (
    <section className="character-section">
      <div className="section-heading">
        <p className="eyebrow">Looks</p>
        <h2>Saved presets</h2>
      </div>
      <form className="look-composer" onSubmit={submitLook}>
        <input
          aria-label="Look name"
          onChange={(event) => setLookDraft((item) => ({ ...item, name: event.target.value }))}
          placeholder="Look name"
          value={lookDraft.name}
        />
        <input
          aria-label="Look notes"
          onChange={(event) => setLookDraft((item) => ({ ...item, description: event.target.value }))}
          placeholder="Notes"
          value={lookDraft.description}
        />
        <button disabled={!lookDraft.name.trim()} type="submit">
          Save Look
        </button>
        <div className="reference-checks">
          {approvedReferences.map((reference) => (
            <label className="checkline" key={reference.assetId}>
              <input
                checked={selectedReferenceIds.includes(reference.assetId)}
                onChange={(event) =>
                  setSelectedReferenceIds((ids) =>
                    event.target.checked ? [...ids, reference.assetId] : ids.filter((id) => id !== reference.assetId),
                  )
                }
                type="checkbox"
              />
              {reference.asset?.displayName ?? reference.assetId}
            </label>
          ))}
        </div>
      </form>
      <div className="look-list">
        {(selectedCharacter.looks ?? []).map((look) => (
          <article className="look-row" key={look.id}>
            <div>
              <strong>{look.name}</strong>
              <span>{look.description || "No notes"}</span>
              <small>{look.approvedReferenceIds?.length ?? 0} approved refs</small>
            </div>
            <div className="review-actions">
              <button onClick={() => setTestLookId(look.id)} type="button">
                Select
              </button>
              <button
                onClick={() =>
                  updateCharacterLook(selectedCharacter.id, look.id, {
                    ...look,
                    recipeSettings: { ...(look.recipeSettings ?? {}), touchedAt: new Date().toISOString() },
                  })
                }
                type="button"
              >
                Refresh
              </button>
              <button onClick={() => deleteCharacterLook(selectedCharacter.id, look.id)} type="button">
                Delete
              </button>
            </div>
          </article>
        ))}
        {selectedCharacter.looks?.length ? null : (
          <div className="empty-panel compact-panel">
            No looks. <HelpLink anchor="saved-presets" topic="characters" />
          </div>
        )}
      </div>
    </section>
  );
}

export function CharacterLoras({
  detachCharacterLora,
  loraEdits,
  loraId,
  loras,
  saveLora,
  selectedCharacter,
  setLoraEdit,
  setLoraId,
  submitLora,
  createLoraDownloadJob,
}) {
  const [pickerOpen, setPickerOpen] = React.useState(false);
  const selectedCatalogLora = loras.find((item) => item.id === loraId) ?? null;
  return (
    <section className="character-section">
      <div className="section-heading">
        <p className="eyebrow">LoRAs</p>
        <h2>Character adapters</h2>
      </div>
      <form className="inline-create" onSubmit={submitLora}>
        <button aria-expanded={pickerOpen} onClick={() => setPickerOpen((open) => !open)} type="button">
          {selectedCatalogLora?.name ?? selectedCatalogLora?.id ?? "Attach imported LoRA"}
        </button>
        <StudioUpdateBadge item={selectedCatalogLora} />
        <StudioUpdateNotice item={selectedCatalogLora} kind="LoRA" onUpdate={createLoraDownloadJob} />
        <button disabled={!loraId} type="submit">
          Attach
        </button>
      </form>
      {pickerOpen ? (
        <div className="lora-picker-panel">
          <LoraPickerList
            loras={loras}
            onAdd={(lora) => {
              setLoraId(lora.id);
              setPickerOpen(false);
            }}
            actionLabel="Select"
            emptyMessage="No imported LoRAs in the library."
          />
        </div>
      ) : null}
      <div className="lora-editor-list">
        {(selectedCharacter.loras ?? []).map((link) => {
          const edit = loraEdits[link.id] ?? editableLora(link);
          const catalogLora = loras.find((item) => item.id === link.id) ?? link;
          return (
            <article className="lora-editor" key={link.id}>
              <div className="lora-editor-head">
                <strong>{link.name}<StudioUpdateBadge item={catalogLora} /></strong>
                <span>{link.copiedIntoProject ? "Project copy" : link.scope}</span>
              </div>
              <StudioUpdateNotice item={catalogLora} kind="LoRA" onUpdate={createLoraDownloadJob} />
              <div className="control-grid compact-controls">
                <label>
                  Name
                  <input onChange={(event) => setLoraEdit(link.id, "name", event.target.value)} value={edit.name} />
                </label>
                <label>
                  Families
                  <input onChange={(event) => setLoraEdit(link.id, "families", event.target.value)} value={edit.families} />
                </label>
                <label>
                  Triggers
                  <input onChange={(event) => setLoraEdit(link.id, "triggerWords", event.target.value)} value={edit.triggerWords} />
                </label>
                <label>
                  Weight
                  <input
                    max={LORA_WEIGHT_MAX}
                    min={LORA_WEIGHT_MIN}
                    onChange={(event) => setLoraEdit(link.id, "defaultWeight", event.target.value)}
                    step={LORA_WEIGHT_STEP}
                    type="number"
                    value={edit.defaultWeight}
                  />
                </label>
              </div>
              <small>Compatibility: {summarizeCompatibility(link)}</small>
              <div className="review-actions">
                <button onClick={() => saveLora(link)} type="button">
                  Save
                </button>
                <button onClick={() => detachCharacterLora(selectedCharacter.id, link.id)} type="button">
                  Detach
                </button>
              </div>
            </article>
          );
        })}
        {selectedCharacter.loras?.length ? null : (
          <div className="empty-panel compact-panel">
            No linked LoRAs. <HelpLink anchor="character-adapters" topic="characters" />
          </div>
        )}
      </div>
    </section>
  );
}

export function CharacterTest({
  addCharacterReference,
  deleteAsset,
  imageModels,
  latestAssets,
  onPreview,
  purgeAsset,
  purgeAssets,
  selectedCharacter,
  setTestCount,
  setTestLookId,
  setTestModel,
  setTestPrompt,
  setTestResolution,
  submitTest,
  testCount,
  testLookId,
  testModel,
  testPrompt,
  testResolution,
  testRefusal,
  testFeedback,
  updateAssetStatus,
  createModelDownloadJob,
  launchPromptBuilder = null,
  // SW-7479: the Test tab's Batch Roulette run (CharacterStudio).
  promptBatch,
}) {
  const [showOutputs, setShowOutputs] = React.useState(false);
  const [viewMode, setViewMode] = React.useState("active");
  // Scope the outputs grid to THIS character (its generated images + approved
  // references) instead of dumping every recent project image, and keep it
  // collapsed by default so it never turns the studio into an endless scroll.
  const scopedAssets = (latestAssets ?? []).filter(
    (asset) =>
      asset.recipe?.normalizedSettings?.characterId === selectedCharacter.id ||
      (asset.metadata?.characterReferences ?? []).some((ref) => ref.characterId === selectedCharacter.id),
  );
  // Discarded (status.trashed) images leave the active grid so they don't keep
  // their slots, but stay reachable through the Trashcan view for restore/purge.
  const activeAssets = scopedAssets.filter((asset) => !asset.status?.trashed);
  const trashedAssets = scopedAssets.filter((asset) => asset.status?.trashed);
  const showingTrash = viewMode === "trashed";
  const characterAssets = showingTrash ? trashedAssets : activeAssets;
  const selectedTestModel = imageModels.find((item) => item.id === testModel) ?? imageModels[0] ?? null;
  const testOptionContext = buildOptionContext({
    operation: "character_test",
    model: selectedTestModel ?? { type: "image" },
  });
  const testGridItems = [
    {
      id: "characterTest.lookId",
      skipPredicate: true,
      binding: {
        value: testLookId,
        onChange: setTestLookId,
        leadingOptions: <option value="">Character defaults</option>,
        options: (selectedCharacter.looks ?? []).map((look) => ({
          value: look.id,
          label: look.name,
        })),
      },
    },
    {
      id: "characterTest.model",
      skipPredicate: true,
      binding: {
        labelNode: (
          <>
            Model
            <StudioUpdateBadge item={selectedTestModel} />
            <StudioUpdateNotice item={selectedTestModel} onUpdate={createModelDownloadJob} />
          </>
        ),
        value: testModel,
        onChange: setTestModel,
        options: imageModels.map((model) => ({
          value: model.id,
          label: updateOptionLabel(model),
        })),
      },
    },
    {
      id: "characterTest.count",
      skipPredicate: true,
      binding: {
        parse: Number,
        value: testCount,
        onChange: setTestCount,
      },
    },
    {
      id: "characterTest.resolution",
      skipPredicate: true,
      binding: {
        value: testResolution,
        onChange: setTestResolution,
        options: CHARACTER_TEST_RESOLUTIONS,
      },
    },
  ];
  return (
    <section className="character-section test-character-panel">
      <div className="section-heading">
        <p className="eyebrow">Test Character</p>
        <h2>Sample outputs</h2>
      </div>
      <form className="test-character-form" onSubmit={(event) => { if (portableFeedbackBlocks(testFeedback)) event.preventDefault(); else submitTest(event); }}>
        <GeneratedOptionControl
          binding={{
            className: "prompt-field",
            value: testPrompt,
            onChange: setTestPrompt,
          }}
          ctx={testOptionContext}
          spec={CHARACTER_OPTION_REGISTRY.require("characterTest.prompt")}
        />
        <CharacterPromptBuilderAction batchReason={portableBatchRefusal(testFeedback)} launchPromptBuilder={launchPromptBuilder} model={selectedTestModel} promptBatch={promptBatch} setPrompt={setTestPrompt} />
        <GeneratedOptionPanel
          className="control-grid"
          context={testOptionContext}
          items={testGridItems}
          registry={CHARACTER_OPTION_REGISTRY}
        />
        <div className="guidance-strip">
          <strong>Preset-only test</strong>
          <span>Outputs use the prompt and the character's attached LoRAs, and record this character in metadata; image-reference conditioning is not active yet.</span>
        </div>
        {portableFeedbackStatus(testFeedback) ? <p role="status">{portableFeedbackStatus(testFeedback)}</p> : null}
        <ValidationSummary issues={testRefusal ? [issue.error(testRefusal.field, testRefusal.detail)] : []} label="Character test errors" />
        <button className="primary-action" disabled={!testPrompt.trim() || portableFeedbackBlocks(testFeedback)} type="submit">
          Test Character
        </button>
        {promptBatch ? <PromptBatchStatus batch={promptBatch} noun="images" /> : null}
      </form>
      <div className="review-panel-head">
        <button className="advanced-toggle" onClick={() => setShowOutputs((value) => !value)} type="button">
          {showOutputs ? "Hide" : "Show"} this character's images ({activeAssets.length})
        </button>
        {showOutputs ? (
          <div className="segmented-control" role="group" aria-label="Character image collection">
            <button className={showingTrash ? "" : "active"} onClick={() => setViewMode("active")} type="button">
              Images ({activeAssets.length})
            </button>
            <button className={showingTrash ? "active" : ""} onClick={() => setViewMode("trashed")} type="button">
              Trashcan ({trashedAssets.length})
            </button>
          </div>
        ) : null}
        {showOutputs && showingTrash ? (
          <EmptyTrashButton assets={trashedAssets} purgeAsset={purgeAsset} purgeAssets={purgeAssets} />
        ) : null}
      </div>
      {showOutputs ? (
        <div className="review-grid">
          {characterAssets.map((asset) => (
            <div className="test-result" key={asset.id}>
              <AssetCard
                asset={asset}
                deleteAsset={deleteAsset}
                onPreview={(previewed) => onPreview(previewed, characterAssets)}
                purgeAsset={purgeAsset}
                updateAssetStatus={updateAssetStatus}
              />
              {showingTrash ? null : (
                <button
                  onClick={() => addCharacterReference(selectedCharacter.id, { assetId: asset.id, approved: true, role: "test-output" })}
                  type="button"
                >
                  Approve as Reference
                </button>
              )}
            </div>
          ))}
          {characterAssets.length ? null : (
            <div className="empty-panel compact-panel">
              {showingTrash
                ? "Trashcan is empty — discarded images for this character will appear here."
                : "No images for this character yet — generate an angle set or a test above."}{" "}
              <HelpLink anchor="test" topic="characters" />
            </div>
          )}
        </div>
      ) : null}
    </section>
  );
}

// sc-4195: CharacterAngleSet and CharacterPoseLibrary were ~260-line copy-paste
// twins (backbone picker, reference row + upload, prompt seeding, submit scaffolding,
// active-job stack, character-images strip — sc-3857 negative prompts and sc-2223
// LoRA changes had to be applied to both). The shared backbone now lives in
// CharacterGenerationPanel, parameterized by a `mode` describing the labels, the
// reference role, the job predicate, the prompt seed, and a mode-controller hook that
// owns the mode-specific controls + the advanced payload it contributes.
export function CharacterGenerationPanel({
  mode,
  selectedCharacter,
  model,
  models,
  catalog,
  approvedReferences,
  assets = [],
  createImageJob,
  importAsset,
  addCharacterReference,
  latestAssets = [],
  imageLocalJobs = [],
  loras = [],
  rememberLocalGenerationJob,
  onCancel,
  onDuplicate,
  onOpenQueue,
  onPreview,
  onRetry,
  createModelDownloadJob,
  createLoraDownloadJob,
  launchPromptBuilder = null,
  // SW-7479: the app's background Character Studio batch and the open project, for Batch Roulette.
  batchController = null,
  activeProject = null,
}) {
  // sc-2003: multi-backbone picker. `models` is the full list of capable backbones
  // (manifest order); `model` is the resolved default (kept for back-compat with the
  // pre-picker callers). The local state below tracks the user's pick.
  const availableModels = React.useMemo(
    () =>
      Array.isArray(models) && models.length > 0
        ? models
        : model
          ? [model]
          : [],
    [model, models],
  );
  const [selectedModelId, setSelectedModelId] = React.useState(
    model?.id ?? availableModels[0]?.id ?? "",
  );
  const activeModel = availableModels.find((item) => item.id === selectedModelId)
    ?? availableModels[0]
    ?? null;
  // Family-filtered LoRA picker (sc-2223), filtered to the active backbone's family.
  const loraSelection = useLoraSelection(loras, activeModel);
  // Advanced tuning (sc-3857): Guidance, Reference strength, Identity structure,
  // Steps, Sampler/Scheduler, editable Negative prompt, Seed. Defaults track the
  // active backbone; values fold into the job's `advanced` dict at submit.
  const advanced = useCharacterAdvancedOptions(activeModel, {
    defaultNegativePrompt: mode.defaultNegativePrompt,
    identityStructureMode: mode.identityStructureMode,
    // Full catalog (not just the capable backbones) so the PiD toggle can check whether the
    // active model's PiD checkpoint is installed (sc-8372). `catalog` carries the download entries.
    catalog,
  });
  const [referenceAssetId, setReferenceAssetId] = React.useState("");
  const [prompt, setPrompt] = React.useState("");
  const [submitting, setSubmitting] = React.useState(false);
  const [status, setStatus] = React.useState("");
  const fileInputRef = React.useRef(null);
  const characterId = selectedCharacter?.id;
  // Mode-specific controls (JSX) + advanced payload + readiness/labels.
  const controller = mode.useController({ activeModel, loraSelection, createLoraDownloadJob });
  const imageRequest = activeModel && selectedCharacter ? {
    mode: "character_image", model: activeModel.id, characterId,
    referenceAssetId, prompt: prompt.trim(),
    negativePrompt: advanced.supportsNegativePrompt ? advanced.negativePrompt : "",
    count: 1, seed: advanced.seedValue,
    width: CHARACTER_PANEL_BASE_DIMENSION, height: CHARACTER_PANEL_BASE_DIMENSION,
    loras: loraSelection.serializedLoras,
    advanced: advanced.buildAdvanced(controller.advancedExtras),
  } : null;
  const imageFeedback = usePortableFeedback("image", imageRequest, activeModel, Boolean(imageRequest && referenceAssetId));
  const imageRefusal = imageFeedback?.state === "invalid" ? imageFeedback.refusal : null;
  // SW-7479 (E18): Batch Roulette from this panel queues one angle-set or pose job per prompt with
  // the panel's backbone, reference, LoRAs and advanced settings. Each job's negative prompt is the
  // panel's box plus that entry's own phrases, where the backbone takes one. The render cap counts
  // every view or pose the jobs make.
  const promptBatch = usePromptBatchRun({
    controller: batchController,
    activeProject,
    settledKey: activeModel?.id,
    portable: imageFeedback,
    origin: mode.batchOrigin,
    prepare: ({ prompts }) => {
      if (!imageRequest) return { error: "choose a character and a backbone first." };
      if (!referenceAssetId) return { error: `choose the ${mode.referenceNoun} first.` };
      if (!controller.isReady || !controller.canSubmit) return { error: controller.notReady ?? "finish this panel's settings first." };
      const requests = prompts.map((entry) => ({
        ...imageRequest,
        prompt: entry.prompt.trim(),
        negativePrompt: advanced.supportsNegativePrompt ? mergeNegativePhrases(advanced.negativePrompt, entry.negativePrompt) : "",
      }));
      const renders = requests.reduce((total, request) => total + controller.expectedThumbnailCount({ payload: request }), 0);
      return { requests, renders, createJob: createImageJob, fallbackError: "Could not enqueue image job.", kind: "image" };
    },
  });

  // Keep the picked reference valid without clobbering the user's choice. A refetch
  // (e.g. the panel's own upload flow via addCharacterReference) hands a fresh
  // `approvedReferences` identity with the same contents; unconditionally snapping to
  // [0] would undo the id we just set. Mirror ImageStudio's guard (ImageStudio.jsx):
  // keep the current id while it's still an approved reference, and only fall back to
  // [0] when it's absent/invalid — which also covers a genuine character switch, since
  // the new character's references won't contain the previous id (sc-8851).
  React.useEffect(() => {
    if (approvedReferences.some((reference) => reference.assetId === referenceAssetId)) {
      return;
    }
    setReferenceAssetId(approvedReferences[0]?.assetId ?? "");
  }, [characterId, approvedReferences, referenceAssetId]);
  React.useEffect(() => {
    setPrompt(mode.seedPrompt(selectedCharacter));
    setStatus("");
    // Only fields consumed by seedPrompt should reset a user's in-progress prompt.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [characterId, selectedCharacter?.name, selectedCharacter?.description, mode]);
  // Reset the picker selection when the available models change (e.g. a new
  // manifest load) so a stale id doesn't lock the panel.
  React.useEffect(() => {
    if (!availableModels.find((item) => item.id === selectedModelId)) {
      setSelectedModelId(availableModels[0]?.id ?? "");
    }
  }, [availableModels, selectedModelId]);

  if (!activeModel || !selectedCharacter) {
    return null;
  }

  // Active jobs for this character's form, derived from the App-level imageLocalJobs
  // so they persist across navigation and stack when multiple runs are in flight
  // (sc-2092 follow-up). The mode predicate keeps the angle/pose cards from stealing
  // each other's jobs when both are visible for the same character.
  const activeJobs = characterFormJobs(imageLocalJobs, characterId, mode.jobPredicate);
  const characterImages = (latestAssets ?? []).filter(
    (asset) =>
      asset.recipe?.normalizedSettings?.characterId === characterId ||
      (asset.metadata?.characterReferences ?? []).some((ref) => ref.characterId === characterId),
  );

  async function onUpload(event) {
    const file = event.target.files?.[0];
    event.target.value = "";
    if (!file) {
      return;
    }
    setStatus("Uploading reference…");
    try {
      const asset = await importAsset(file, { throwOnError: false });
      if (asset?.id) {
        // Approve the reference first, THEN select it (sc-8851). addCharacterReference
        // triggers a characters refetch that folds the new asset into approvedReferences;
        // selecting only after it lands means the reference-selection guard sees a valid
        // id and keeps it, instead of the id being set while it's still absent from
        // approvedReferences (which the guard would immediately snap back to [0]).
        const attached = await addCharacterReference(characterId, { assetId: asset.id, approved: true, role: mode.referenceRole });
        if (!attached) throw new Error("Could not attach the reference. Try again.");
        setReferenceAssetId(asset.id);
        setStatus("");
      } else {
        setStatus("Upload failed — try another image.");
      }
    } catch (error) {
      setStatus(error?.message || "Reference upload failed — try again.");
    }
  }

  async function generate() {
    if (!referenceAssetId || !controller.canSubmit || submitting || !activeModel || portableFeedbackBlocks(imageFeedback)) {
      return;
    }
    setSubmitting(true);
    setStatus("");
    try {
      const job = await createImageJob(imageRequest);
      if (job?.id) {
        rememberLocalGenerationJob?.("image", job);
        setStatus("");
      } else {
        setStatus("Could not start the job — check the error banner.");
      }
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <section className="character-section">
      <div className="section-heading">
        <p className="eyebrow">{mode.eyebrow}</p>
        <h2>{mode.title(activeModel, selectedCharacter)}</h2>
      </div>
      {mode.renderIntro(activeModel)}
      {availableModels.length > 1 ? (
        <label>
          Backbone
          <StudioUpdateBadge item={activeModel} />
          <select
            onChange={(event) => setSelectedModelId(event.target.value)}
            value={selectedModelId}
          >
            {availableModels.map((backbone) => (
              <option key={backbone.id} value={backbone.id}>
                {updateOptionLabel(backbone)}
              </option>
            ))}
          </select>
        </label>
      ) : null}
      {availableModels.length === 1 ? <StudioUpdateBadge item={activeModel} /> : null}
      <SourcePrecisionField model={activeModel} className="settings-field" />
      <StudioUpdateNotice item={activeModel} onUpdate={createModelDownloadJob} />
      {approvedReferences.length ? (
        <div className="reference-thumb-row">
          {approvedReferences.map((reference) => (
            <button
              aria-label={`Use ${reference.asset?.displayName ?? reference.assetId} as the ${mode.referenceNoun}`}
              aria-pressed={reference.assetId === referenceAssetId}
              className={reference.assetId === referenceAssetId ? "reference-thumb active" : "reference-thumb"}
              key={reference.assetId}
              onClick={() => setReferenceAssetId(reference.assetId)}
              type="button"
            >
              {reference.asset ? <AssetMedia asset={reference.asset} controls={false} /> : <span>Missing asset</span>}
            </button>
          ))}
        </div>
      ) : (
        <p className="inline-warning">No approved reference yet — upload one below or approve a reference above.</p>
      )}
      {controller.controls}
      <div className="inline-create">
        <button onClick={() => fileInputRef.current?.click()} type="button">
          Upload reference
        </button>
        <input accept="image/*" hidden onChange={onUpload} ref={fileInputRef} type="file" />
        <button disabled={!referenceAssetId || !controller.isReady || submitting || portableFeedbackBlocks(imageFeedback)} onClick={generate} type="button">
          {submitting ? "Starting…" : controller.submitLabel}
        </button>
      </div>
      {portableFeedbackStatus(imageFeedback) ? <p role="status">{portableFeedbackStatus(imageFeedback)}</p> : null}
      {batchController ? <PromptBatchStatus batch={promptBatch} noun="images" /> : null}
      <ValidationSummary issues={imageRefusal ? [issue.error(imageRefusal.field, imageRefusal.detail)] : []} label="Character image errors" />
      <GeneratedOptionControl
        binding={{
          value: prompt,
          onChange: setPrompt,
          inputProps: { rows: 2 },
        }}
        spec={CHARACTER_OPTION_REGISTRY.require("characterTest.prompt")}
      />
      <CharacterPromptBuilderAction
        launchPromptBuilder={launchPromptBuilder}
        model={activeModel}
        batchReason={portableBatchRefusal(imageFeedback)}
        promptBatch={batchController ? promptBatch : undefined}
        setNegativePrompt={advanced.supportsNegativePrompt ? advanced.setNegativePrompt : null}
        setPrompt={setPrompt}
      />
      <CharacterAdvancedOptions
        state={advanced}
        baseWidth={CHARACTER_PANEL_BASE_DIMENSION}
        baseHeight={CHARACTER_PANEL_BASE_DIMENSION}
      />
      {activeJobs.length ? (
        <div className="worker-progress-card-stack local-job-stack">
          {activeJobs.map((job) => (
            <WorkerProgressCard
              key={job.id}
              job={{
                ...job,
                payload: {
                  ...job.payload,
                  characterId: selectedCharacter?.id,
                  characterName: selectedCharacter?.name,
                },
              }}
              thumbnailsVariant="image-grid"
              thumbnailAssets={jobImageAssets(job, assets)}
              expectedThumbnailCount={controller.expectedThumbnailCount(job)}
              onThumbnailClick={(previewed) => onPreview?.(previewed, jobImageAssets(job, assets))}
              onCancel={onCancel}
              onRetry={onRetry}
              onDuplicate={onDuplicate}
              onOpenQueue={onOpenQueue}
            />
          ))}
        </div>
      ) : null}
      {!activeJobs.length && status ? <p className="inline-warning">{status}</p> : null}
      {characterImages.length ? (
        <div className="reference-thumb-row">
          {characterImages.map((asset) => (
            <button
              aria-label={`Preview ${asset.displayName ?? asset.id}`}
              className="reference-thumb"
              key={asset.id}
              onClick={() => onPreview?.(asset, characterImages)}
              type="button"
            >
              <AssetMedia asset={asset} controls={false} />
              <LikenessBadge asset={asset} />
            </button>
          ))}
        </div>
      ) : null}
    </section>
  );
}

// Angle-set mode controller: KeypointCollection override (InstantID only) + the
// angleSet flag. One reference -> all of the backbone's view angles in one batch job.
function useAngleController({ activeModel, loraSelection, createLoraDownloadJob }) {
  const angleCount = activeModel?.ui?.viewAngles?.length ?? 0;
  // Key Point Library override (sc-4435/sc-4450): only InstantID consumes the angle
  // kps collection (the landmark-ControlNet family — `identityStructure`); the
  // prompt-driven tiers iterate the built-in angle prompts and ignore it. `""` = run
  // the active default collection. `overrideCount` sizes the run to a chosen
  // collection's variable angle count; null falls back to the backbone's nominal count.
  const supportsKpsCollections = Boolean(activeModel?.ui?.identityStructure);
  const [keypointCollectionId, setKeypointCollectionId] = React.useState("");
  const [overrideCount, setOverrideCount] = React.useState(null);
  const onPickCollection = React.useCallback((id, collection) => {
    setKeypointCollectionId(id);
    setOverrideCount(id ? (collection?.orderedPresetIds?.length ?? null) : null);
  }, []);
  // Clear a stale angle-set override when switching to a backbone that can't use it.
  React.useEffect(() => {
    if (!supportsKpsCollections) {
      setKeypointCollectionId("");
      setOverrideCount(null);
    }
  }, [supportsKpsCollections]);
  const effectiveAngleCount = overrideCount ?? angleCount;
  return {
    controls: (
      <>
        <LoraPickerField selection={loraSelection} onUpdateLora={createLoraDownloadJob} />
        {supportsKpsCollections ? (
          <KeypointCollectionField value={keypointCollectionId} onChange={onPickCollection} />
        ) : null}
      </>
    ),
    advancedExtras: {
      angleSet: true,
      ...(supportsKpsCollections && keypointCollectionId ? { keypointCollectionId } : {}),
    },
    isReady: true,
    canSubmit: true,
    submitLabel: `Generate angle set (${effectiveAngleCount} views)`,
    expectedThumbnailCount: () => effectiveAngleCount,
  };
}

// One-click multi-angle "turnaround": one reference -> all of the InstantID model's
// view angles in a single batch job (advanced.angleSet). Only rendered when an
// InstantID-style model (one that declares ui.viewAngles) is available.
const ANGLE_MODE = {
  eyebrow: "Angle set",
  // SW-7479: names this panel on a Batch Roulette run the Character Studio panels share.
  batchOrigin: "Angles",
  title: (activeModel) => `${activeModel.name} turnaround`,
  // The set runs a softer landmark lock by default than single-image (sc-8354). Seed the
  // Identity-structure slider from the backbone's `identityStructure.angleSetDefault` so the
  // surfaced control matches what the worker runs (and the emitted value doesn't pin it back to
  // the single-image 0.80).
  identityStructureMode: "angleSet",
  defaultNegativePrompt: ANGLE_SET_NEGATIVE_PROMPT,
  referenceRole: "angle-set-reference",
  referenceNoun: "angle-set reference",
  jobPredicate: isAngleSetJob,
  // Seed with the character's appearance notes (face-identity engines preserve face
  // but not hair/wardrobe, so describe them here for a consistent turnaround) + tight
  // framing.
  seedPrompt: (character) => {
    const appearance = (character?.description ?? "").trim() || character?.name || "the character";
    return `${appearance}, head and shoulders, neutral expression, consistent outfit, plain grey background, face clearly visible, sharp focus, photorealistic`;
  },
  renderIntro: (activeModel) => (
    <>
      <p>
        Generate {activeModel?.ui?.viewAngles?.length ?? 0} consistent views of this character (front, three-quarters,
        profiles, up/down and the diagonals) from one reference, in a single job. A good starting set for curating a
        character LoRA.
      </p>
      {activeModel?.ui?.identityStructure ? (
        <p className="structured-hint">
          Lower <strong>Identity structure</strong> (under Advanced) to sharpen the off-axis views — it trades a little
          identity for a cleaner image. It can't fully rescue the most extreme up/down angles, and the set stays softer
          than a real photo; for a final pass, run the outputs through the image refine path.
        </p>
      ) : null}
    </>
  ),
  useController: useAngleController,
};

export function CharacterAngleSet({ angleModel, angleModels, ...props }) {
  return <CharacterGenerationPanel mode={ANGLE_MODE} model={angleModel} models={angleModels} {...props} />;
}

// Persistent per-character asset gallery: every image generated in association with the
// character (recipe.normalizedSettings.characterId) or referencing it
// (metadata.characterReferences). Reads the full project asset list, so character outputs
// persist beyond the transient "recent generations" window (sc-2076).
// On-demand "compare image to another" likeness control (epic 4406, sc-4415). Lives on each Character
// Studio asset card: the user picks one of the character's APPROVED Reference Assets (the SOURCE
// identity face) and compares the card's image (the CANDIDATE) against it, seeing the face-likeness
// score with the SAME band + N/A framing as the rest of the epic (via `LikenessBadge`). Reuses the
// shared worker scorer through `compareFaceLikeness` — no new scoring here. Non-fatal: a no-face /
// non-frontal candidate is an honest N/A result (rendered by the badge), and a hard failure surfaces an
// inline error, never crashing the panel.
export function LikenessCompare({ candidateAsset, approvedReferences = [], projectId, compareFaceLikeness, active = true }) {
  const [open, setOpen] = React.useState(false);
  // The help icon opens the likeness section while a comparison is open on the visible Assets tab
  // (SW-7501). Every tab panel stays mounted, so `active` says whether this one is showing.
  useHelpSubView(characterStudioHelp, { likeness: active && open && approvedReferences.length ? "open" : null });
  // Default the source to the first approved reference (the primary identity face).
  const [sourceAssetId, setSourceAssetId] = React.useState(approvedReferences[0]?.assetId ?? "");
  // "idle" | "running" | "done" | "error"
  const [status, setStatus] = React.useState("idle");
  const [result, setResult] = React.useState(null);
  const [errorMessage, setErrorMessage] = React.useState("");

  React.useEffect(() => {
    // Keep a valid default selected as the approved set changes (or clear when none remain).
    setSourceAssetId((current) => {
      if (current && approvedReferences.some((reference) => reference.assetId === current)) {
        return current;
      }
      return approvedReferences[0]?.assetId ?? "";
    });
  }, [approvedReferences]);

  const sourceReference = approvedReferences.find((reference) => reference.assetId === sourceAssetId);
  const sourceLabel = sourceReference?.asset?.displayName ?? sourceReference?.assetId ?? null;
  const canCompare =
    typeof compareFaceLikeness === "function" &&
    !!projectId &&
    !!candidateAsset?.id &&
    !!sourceAssetId &&
    status !== "running";

  async function runCompare() {
    if (!canCompare) {
      return;
    }
    setStatus("running");
    setResult(null);
    setErrorMessage("");
    try {
      const block = await compareFaceLikeness({
        sourceAssetId,
        candidateAssetId: candidateAsset.id,
        projectId,
      });
      setResult(block);
      setStatus("done");
    } catch (error) {
      setErrorMessage(error?.message || "Likeness compare failed.");
      setStatus("error");
    }
  }

  if (!approvedReferences.length) {
    // No approved Reference Asset to compare against — there is no source identity yet.
    return null;
  }

  if (!open) {
    return (
      <button
        className="likeness-compare-toggle"
        onClick={() => setOpen(true)}
        type="button"
      >
        Compare likeness
      </button>
    );
  }

  return (
    <div className="likeness-compare">
      <label className="likeness-compare-source">
        <span>Compare to reference</span>
        <select
          aria-label="Reference asset to compare against"
          disabled={status === "running"}
          onChange={(event) => setSourceAssetId(event.target.value)}
          value={sourceAssetId}
        >
          {approvedReferences.map((reference) => (
            <option key={reference.assetId} value={reference.assetId}>
              {reference.asset?.displayName ?? reference.assetId}
            </option>
          ))}
        </select>
      </label>
      <div className="likeness-compare-actions">
        <button disabled={!canCompare} onClick={runCompare} type="button">
          {status === "running" ? "Comparing…" : "Compare"}
        </button>
        <button className="secondary-action" onClick={() => setOpen(false)} type="button">
          Close
        </button>
      </div>
      {status === "running" ? (
        <p className="likeness-compare-status muted" role="status">
          Scoring face likeness…
        </p>
      ) : null}
      {status === "error" ? (
        <p className="likeness-compare-status inline-warning" role="alert">
          {errorMessage}
        </p>
      ) : null}
      {status === "done" && result ? (
        <div className="likeness-compare-result">
          {/* The compare result carries the SAME shape the badge bands (score/detected/reason); a
              no-face / non-frontal candidate renders the honest N/A chip, not a low number. */}
          <LikenessBadge faceLikeness={result} sourceLabel={sourceLabel} />
        </div>
      ) : null}
    </div>
  );
}

export function CharacterAssets({
  active = true,
  selectedCharacter,
  assets = [],
  approvedReferences = [],
  projectId,
  importAsset,
  addCharacterReference,
  compareFaceLikeness,
  onPreview,
  deleteAsset,
  purgeAsset,
  purgeAssets,
  updateAssetStatus,
}) {
  const [viewMode, setViewMode] = React.useState("active");
  const [importOpen, setImportOpen] = React.useState(false);
  const [importStatus, setImportStatus] = React.useState("");
  const [searchQuery, setSearchQuery] = React.useState("");
  const characterId = selectedCharacter?.id;
  // Same multi-select toolbar as the Assets page, including tagging and bulk actions.
  const batch = useAssetBatch({ selectionScope: `${projectId}:${characterId}:${viewMode}` });
  React.useEffect(() => { setSearchQuery(""); }, [projectId, characterId]);
  // sc-6042: attach project-selected or freshly-uploaded assets to this character.
  // addCharacterReference is the canonical asset↔character link (it writes both the
  // character's references[] and the asset's metadata.characterReferences), so the
  // imports immediately surface in this gallery and the reference picker. Added
  // unapproved so they're library members, not auto-promoted identity references.
  async function importAssetIds(assetIds) {
    if (!characterId || !addCharacterReference) {
      throw new Error("Character attachment is unavailable.");
    }
    const failedIds = [];
    for (const assetId of assetIds) {
      try {
        const result = await addCharacterReference(characterId, { assetId, approved: false, role: "import" });
        if (!result) failedIds.push(assetId);
      } catch {
        failedIds.push(assetId);
      }
    }
    const attached = assetIds.length - failedIds.length;
    setImportStatus(`Attached ${attached} of ${assetIds.length} assets.`);
    return { attached, failedIds };
  }
  if (!selectedCharacter) {
    return null;
  }
  const referenceAssetIds = characterAssetIds(selectedCharacter);
  const scopedAssets = (assets ?? [])
    .filter(
      (asset) =>
        // Images, extracted frames, and generated videos all belong in the
        // character's asset library (sc-2296) — the Assets tab is the home for
        // every piece of media made for or referencing this character.
        (asset.type === "image" || asset.type === "frame" || asset.type === "video") &&
        assetMatchesCharacter(asset, characterId, selectedCharacter, referenceAssetIds),
    )
    .sort((left, right) => new Date(right.createdAt ?? 0) - new Date(left.createdAt ?? 0));
  // Discarded (status.trashed) images drop out of the main grid so they no
  // longer hold their slots, but stay reachable through the Trashcan view for
  // restore or permanent purge.
  const activeAssets = scopedAssets.filter((asset) => !asset.status?.trashed);
  const trashedAssets = scopedAssets.filter((asset) => asset.status?.trashed);
  const showingTrash = viewMode === "trashed";
  const searchNeedle = searchQuery.trim().toLowerCase();
  const visibleAssets = (showingTrash ? trashedAssets : activeAssets)
    .filter((asset) => assetMatchesSearch(asset, searchNeedle));
  return (
    <section className="character-section">
      <div className="section-heading">
        <p className="eyebrow">Character assets</p>
        <h2>
          Generated for {selectedCharacter.name}
          {activeAssets.length ? ` (${activeAssets.length})` : ""}
        </h2>
      </div>
      <div className="trash-controls">
        <div className="segmented-control" role="group" aria-label="Character asset collection">
          <button className={showingTrash ? "" : "active"} onClick={() => setViewMode("active")} type="button">
            Media ({activeAssets.length})
          </button>
          <button className={showingTrash ? "active" : ""} onClick={() => setViewMode("trashed")} type="button">
            Trashcan ({trashedAssets.length})
          </button>
        </div>
        {/* sc-6042: bring Project assets or local files into this character's
            library so they become selectable in the Reference picker. */}
        <button
          className="secondary-action character-import-button"
          disabled={!characterId}
          onClick={() => setImportOpen(true)}
          type="button"
        >
          Import
        </button>
        {showingTrash ? (
          <EmptyTrashButton assets={trashedAssets} purgeAsset={purgeAsset} purgeAssets={purgeAssets} />
        ) : null}
      </div>
      <div className="toolbar character-asset-search">
        <input
          aria-label="Search character assets"
          onChange={(event) => setSearchQuery(event.target.value)}
          placeholder="Search name, prompt, or tags…"
          type="search"
          value={searchQuery}
        />
        <button
          disabled={!visibleAssets.length}
          onClick={() => batch.selectAll(visibleAssets.map((asset) => asset.id))}
          type="button"
        >
          Select all ({visibleAssets.length})
        </button>
      </div>
      {importStatus ? <p role="status">{importStatus}</p> : null}
      {importOpen ? (
        <CharacterImportDialog
          assets={assets}
          character={selectedCharacter}
          characterId={characterId}
          characterName={selectedCharacter.name}
          importAsset={importAsset}
          onClose={() => setImportOpen(false)}
          onImport={importAssetIds}
          projectId={projectId}
        />
      ) : null}
      {/* Hide Discard in the Trashcan view (already discarded); offer the Main Library as a
          Move target so character media can be promoted back out (sc-8341). */}
      <AssetSelectionBar batch={batch} showDiscard={!showingTrash} allowLibraryTarget />
      {visibleAssets.length ? (
        <div className="asset-grid character-asset-grid">
          {visibleAssets.map((asset) => (
            <div
              className={batch.selectedAssetIds.has(asset.id) ? "asset-tile-wrap asset-tile-windowed selected" : "asset-tile-wrap asset-tile-windowed"}
              key={asset.id}
            >
              <label className="asset-tile-check">
                <input
                  aria-label={`Select ${asset.displayName ?? asset.id}`}
                  checked={batch.selectedAssetIds.has(asset.id)}
                  onChange={() => batch.toggleSelect(asset.id)}
                  type="checkbox"
                />
              </label>
              <article className="asset-tile character-asset-card">
                <button
                  aria-label={`Preview ${asset.displayName ?? asset.id}`}
                  className="character-asset-media"
                  onClick={() => onPreview?.(asset, visibleAssets)}
                  type="button"
                >
                  <AssetMedia asset={asset} controls={false} />
                  <LikenessBadge asset={asset} />
                </button>
                <strong>{asset.displayName ?? asset.id}</strong>
                {asset.tags?.length ? (
                  <div className="asset-tile-tags">
                    {asset.tags.map((tag) => <span className="asset-tag compact" key={tag}>{tag}</span>)}
                  </div>
                ) : null}
                <div className="character-asset-card-actions">
                  {showingTrash ? (
                    <>
                      <button onClick={() => updateAssetStatus?.(asset, { trashed: false })} type="button">
                        Restore
                      </button>
                      <button onClick={() => purgeAsset?.(asset)} type="button">
                        Purge
                      </button>
                    </>
                  ) : (
                    <button onClick={() => deleteAsset?.(asset)} type="button">
                      Discard
                    </button>
                  )}
                </div>
                {/* sc-4415: compare this image (candidate) to an approved Reference Asset (source)
                    identity face. Only meaningful for still images and outside the Trashcan view. */}
                {!showingTrash && asset.type === "image" ? (
                  <LikenessCompare
                    active={active}
                    approvedReferences={approvedReferences}
                    candidateAsset={asset}
                    compareFaceLikeness={compareFaceLikeness}
                    projectId={projectId}
                  />
                ) : null}
              </article>
            </div>
          ))}
        </div>
      ) : (
        <p className="muted">
          {searchNeedle
            ? "No character assets match your search."
            : showingTrash
            ? "Trashcan is empty — discarded media for this character will appear here."
            : "No media yet. Angle sets, pose generations, character tests, and any character image or video render collect here automatically."}{" "}
          {searchNeedle ? null : <HelpLink anchor="assets" topic="characters" />}
        </p>
      )}
      <AssetBatchModal batch={batch} />
    </section>
  );
}

// Training datasets associated with this character (sc-2022). The character is
// the hub for its references, looks, LoRAs, and — here — its LoRA training data.
// This is UI grouping over the shared TrainingDataset backend: "Open" deep-links
// into the Dataset editor, and "Create from images" seeds a new associated
// dataset from the character's generated images. No dataset logic is duplicated.
export function CharacterDatasets({
  selectedCharacter,
  projectId,
  datasets = [],
  imageCount = 0,
  onOpenDataset,
  onCreateDataset,
  creating = false,
}) {
  if (!selectedCharacter) {
    return null;
  }
  const coverAsset = (dataset) => datasetCoverAsset(dataset, projectId);
  return (
    <section className="character-section character-datasets">
      <div className="section-heading">
        <p className="eyebrow">Training datasets</p>
        <h2>
          For {selectedCharacter.name}
          {datasets.length ? ` (${datasets.length})` : ""}
        </h2>
      </div>
      {datasets.length ? (
        <ul className="character-dataset-list">
          {datasets.map((dataset) => {
            const cover = coverAsset(dataset);
            return (
              <li className="character-dataset-row" key={dataset.id}>
                <span className="character-dataset-cover">
                  {cover ? <AssetMedia asset={cover} controls={false} /> : <span className="thumb-placeholder" />}
                </span>
                <span className="character-dataset-meta">
                  <strong>{dataset.name}</strong>
                  <span className="muted">
                    {dataset.itemCount ?? 0} image{(dataset.itemCount ?? 0) === 1 ? "" : "s"} · {dataset.status ?? "draft"}
                  </span>
                </span>
                <button className="secondary-action" onClick={() => onOpenDataset?.(dataset.id)} type="button">
                  Open
                </button>
              </li>
            );
          })}
        </ul>
      ) : (
        <p className="muted">
          No datasets yet for this character. Create one from its images to start a LoRA.{" "}
          <HelpLink anchor="training-datasets" topic="characters" />
        </p>
      )}
      <div className="detail-actions">
        <button
          className="primary-action"
          disabled={creating || imageCount === 0}
          onClick={() => onCreateDataset?.()}
          type="button"
        >
          {creating ? "Creating…" : `Create dataset from ${imageCount} image${imageCount === 1 ? "" : "s"}`}
        </button>
      </div>
    </section>
  );
}

// Pose library: pick one or more poses from the bundled OpenPose gallery and generate
// the character in each, in a single batch job (advanced.poses) sharing one seed for
// wardrobe/hair consistency. An OpenPose ControlNet drives the pose; a face-restoration
// pass re-imposes identity at the small full-body face size. Shares
// CharacterGenerationPanel with the angle set (sc-4195).
function usePoseController({ activeModel, loraSelection, createLoraDownloadJob }) {
  // User-created poses join the built-in library in both the picker and the
  // id→keypoints resolver used to build the job, so saved poses can generate.
  const loadUserPoses = useUserPoseLoader();
  const { byId } = usePoseLibrary({ loadUserPoses });
  const [selectedPoseIds, setSelectedPoseIds] = React.useState([]);
  const [faceRestore, setFaceRestore] = React.useState(false);
  // Strict ControlNet strength follows the selected provider's range and default. Legacy
  // pose models without a descriptor retain their existing 0.9 default.
  const scaleConfig = activeModel?.ui?.controlScale;
  const [controlScale, setControlScale] = React.useState(scaleConfig?.default ?? 0.9);
  React.useEffect(() => {
    setControlScale(scaleConfig?.default ?? 0.9);
  }, [activeModel?.id, scaleConfig?.default]);
  const supportsControlScale = Boolean(activeModel?.ui?.poseControlScale);
  const overlayBaseModel = controlOverlayBaseModelFor(activeModel);
  const [overlayId, setOverlayId] = React.useState(null);
  React.useEffect(() => { setOverlayId(null); }, [overlayBaseModel]);

  function togglePose(id) {
    setSelectedPoseIds((ids) => (ids.includes(id) ? ids.filter((value) => value !== id) : [...ids, id]));
  }

  const poses = selectedPoseIds.map((id) => byId[id]).filter(Boolean).map((pose) => ({
    id: pose.id,
    keypoints: pose.keypoints,
    // Forward DWPose hand/face keypoints when a pose carries them (sc-2257) — the
    // strict Z-Image tier renders them for a firmer, more in-distribution lock.
    ...(pose.hands ? { hands: pose.hands } : {}),
    ...(pose.face ? { face: pose.face } : {}),
  }));

  const poseOptionContext = buildOptionContext({
    operation: "character_image",
    model: activeModel ?? { type: "image" },
  });
  const poseOptionItems = [
    {
      key: "control-overlay",
      visible: Boolean(overlayBaseModel),
      render: () => (
        <ControlOverlayPicker
          baseModel={overlayBaseModel}
          onOverlayChange={setOverlayId}
          selectedOverlayId={overlayId}
        />
      ),
    },
    {
      id: "advanced.poses",
      skipPredicate: true,
      binding: {
        categoryFilter: true,
        loadUserPoses,
        onClear: () => setSelectedPoseIds([]),
        onToggle: togglePose,
        selectedIds: selectedPoseIds,
      },
    },
    {
      id: "advanced.faceRestore",
      skipPredicate: true,
      binding: {
        label: "Restore face (sharper identity; off keeps the raw render — fewer blend artifacts)",
        value: faceRestore,
        onChange: setFaceRestore,
      },
    },
    {
      id: "advanced.controlScale",
      visible: supportsControlScale,
      skipPredicate: true,
      binding: {
        renderer: "range",
        layout: "field",
        className: "control-scale-field",
        rowClassName: "lora-weight-row",
        valueClassName: "lora-weight-value",
        labelNode: <span>Pose lock strength</span>,
        ariaLabel: "Pose lock strength",
        min: scaleConfig?.min ?? 0.5,
        max: scaleConfig?.max ?? 1.5,
        step: scaleConfig?.step ?? 0.05,
        parse: Number,
        value: controlScale,
        onChange: setControlScale,
        valueDisplay: controlScale.toFixed(2),
        hint: (
          <p className="field-hint">
            How strongly the ControlNet locks the pose. Lower values allow more variation;
            higher values follow the pose more closely.
          </p>
        ),
      },
    },
    {
      key: "lora-picker",
      render: () => <LoraPickerField selection={loraSelection} onUpdateLora={createLoraDownloadJob} />,
    },
  ];

  return {
    controls: (
      <GeneratedOptionPanel
        as={React.Fragment}
        context={poseOptionContext}
        customRenderers={CHARACTER_PANEL_CUSTOM_RENDERERS}
        items={poseOptionItems}
        registry={CHARACTER_OPTION_REGISTRY}
      />
    ),
    advancedExtras: {
      poses,
      faceRestore,
      ...(supportsControlScale ? { controlScale } : {}),
      ...(overlayBaseModel && overlayId ? { controlWeights: { overlayId } } : {}),
    },
    isReady: selectedPoseIds.length > 0,
    notReady: "pick at least one pose first.",
    canSubmit: poses.length > 0,
    submitLabel: `Generate ${selectedPoseIds.length || ""} pose${selectedPoseIds.length === 1 ? "" : "s"}`.replace("  ", " "),
    expectedThumbnailCount: (job) =>
      Array.isArray(job.payload?.advanced?.poses) ? job.payload.advanced.poses.length : selectedPoseIds.length,
  };
}

// Only rendered for a model that supports the pose library (ui.poseLibrary).
const POSE_MODE = {
  eyebrow: "Pose library",
  batchOrigin: "Poses",
  title: (activeModel, character) => `Generate ${character.name} in a pose`,
  defaultNegativePrompt: POSE_LIBRARY_NEGATIVE_PROMPT,
  referenceRole: "pose-set-reference",
  referenceNoun: "pose reference",
  jobPredicate: isPoseLibraryJob,
  // Pose-neutral prompt: the skeleton sets the stance, so describe only appearance +
  // outfit/shoes (face-identity engines preserve the face but NOT hair/wardrobe).
  seedPrompt: (character) => {
    const appearance = (character?.description ?? "").trim() || character?.name || "the character";
    return `${appearance}, consistent outfit and shoes, plain grey background, soft even lighting, sharp focus, photorealistic`;
  },
  renderIntro: () => (
    <p>
      Pick one or more poses and generate this character in each, in a single job. The strict tier (InstantID) uses an
      OpenPose ControlNet to enforce the pose and a face-restoration pass to anchor identity; the best-effort tiers
      (Qwen-Lightning, FLUX.2-klein) approximate the pose via multi-image reference.
    </p>
  ),
  useController: usePoseController,
};

export function CharacterPoseLibrary({ poseModel, poseModels, ...props }) {
  return <CharacterGenerationPanel mode={POSE_MODE} model={poseModel} models={poseModels} {...props} />;
}
