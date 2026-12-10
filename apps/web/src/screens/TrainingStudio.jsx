import { usePageLeaveGuard } from "../hooks/usePageLeaveGuard.js";
import { LOOP_CAPTIONER, LOOP_UTILITY_REPO, loopUtilityModel, loopUtilityTier } from "../loopUtility.js";
import { portableFeedbackBlocks } from "../portableFeedbackState.js";
import { formatDecimalGb } from "../formatting.js";
import React, { useCallback, useEffect, useInsertionEffect, useMemo, useRef, useState } from "react";
import { isImageUpload, isCaptionUpload, uploadFileBaseName, uploadFileExtension, uploadFiles } from "../uploadFiles.js";
import { useAppContext } from "../context/AppContext.js";
import { ModelAvailabilityGate } from "../components/ModelAvailabilityGate.jsx";
import {
  DEFAULT_CAPABILITIES,
  activeGatingBackend,
  lokrOnWanBlocked,
  missingRequiredModels,
  trainingKernelBlocked,
} from "../modelEligibility.js";
import { API_BASE_URL, checkIrisDataset, irisItemSidecar, isAbortError } from "../api.js";
import { errorMessage } from "../errorMessage.js";
import { Icon } from "../components/Icons.jsx";
import { WorkerProgressCard } from "../components/WorkerProgressCard.jsx";
import { TrainingRunHistory } from "./training/TrainingRunHistory.jsx";
import { RefModPanel } from "./training/RefModPanel.jsx";
import { JOY_CAPTION_MODEL_ID, POSE_DETECT_MODEL_ID, terminalStatuses } from "../constants.js";
import {
  buildJoyCaptionPrompt,
  defaultCaptionSettings,
  joyCaptionModel,
  parseCaptionTriggerWords,
} from "../training/joyCaptionPrompts.js";
import { asText, boundedNumber, integerFromDraft } from "../training/drafts.js";
import { subjectMaskFileError } from "../training/subjectMasks.js";
import { trainingBaseState, trainingBaseTier } from "../trainingBase.js";
import {
  appendReferences,
  captionDraftsFromDataset,
  datasetItemSelectionKey,
  datasetOwnedAssets,
  datasetPayload,
  datasetReferenceAssets,
  datasetReferenceCap,
  assetDisplayName,
  isDatasetItemExtrasMerge,
  mergeDatasetItemExtras,
  preserveUneditedDatasetCaptions,
  normalizeDatasetAssetIds,
  referenceDraftsFromDataset,
  selectionAfterDuplicateRemoval,
} from "../training/datasetHelpers.js";
import {
  captionHash,
  nextDismissedChecks,
  readinessBySelectionKey,
  readinessQueryParams,
  trainBlockedByReadiness,
} from "../training/datasetReadiness.js";
import {
  configDraftFromTarget,
  configReseedDecision,
  configValidation,
  draftWithResolution,
  SUBJECT_SEGMENTER_MODEL_ID,
  subjectMaskConsumerField,
  subjectMaskCoverage,
  defaultGpuOptions,
  defaultOptimizerOptions,
  defaultPresetForTarget,
  isFullFinetuneNetworkType,
  loraTargetModulesDraft,
  lrSchedulerOptions,
  mergeCustomizedConfigDraft,
  presetForQualityTier,
  presetsForTarget,
  promptListToLines,
  qualityTiersForPreset,
  rangeOptions,
  samplePromptsFromTrigger,
  trainingAdapterFor,
  trainingAdapterModelId,
  trainingAdapterVersionOptions,
  trainingConfigSnapshot,
  trainingLicenseAckKey,
  trainingTargetLicense,
} from "../training/trainingConfig.js";
import { readLicenseAck, writeLicenseAck } from "../licenseAcknowledgment.js";
import {
  mergeTrainedLoraOfferDecisions,
  rememberTrainedLoraOfferDecision,
  trainedLoraDecisionsKey,
  trainedLoraOfferCandidate,
} from "../training/trainedLoraOffer.js";
import { appConfirm } from "../appConfirm.jsx";
import { useValidation } from "../validation/useValidation.js";
import { usePortableFeedback } from "../hooks/usePortableFeedback.js";
import { ConfigureJobPanel } from "./training/ConfigureJobPanel.jsx";
import {
  IRIS_TRAINING_KERNEL,
  irisCaptionFieldOptions,
  irisObjective,
  irisPreviousRuns,
  isIrisGenerationTarget,
  trainingLaneFromCapabilities,
} from "../training/irisOptions.js";
import { irisTrainingResourceIds } from "../training/irisTaskOptions.js";
import { useIrisDataWalk } from "../training/useIrisDataWalk.js";
import { useIrisMetrics, useIrisPlanCheck, useIrisStagePresets } from "../training/useIrisCurricula.js";
import { IrisRunMetrics } from "./training/IrisCurriculaOptions.jsx";
import { collectCaptionSidecars, isJsonCaptionSidecar } from "../training/captionSidecars.js";
import { useLatestHandlers } from "../training/useLatestHandlers.js";
import { useDatasetDraft } from "../training/useDatasetDraft.js";
import { DatasetEditorPanel } from "./training/DatasetEditorPanel.jsx";
import { HelpLink } from "../help/HelpLink.jsx";
import { useHelpSubView, useRestoredSubView } from "../help/useHelpSubView.js";
import { trainingStudioHelp } from "./training/trainingStudio.help.js";
import { dataSetsHelp } from "./training/dataSets.help.js";

// Re-exported for callers/tests that import the pure config builders from the
// screen; the implementations now live in ../training/trainingConfig.js (sc-4199).
export { configDraftFromTarget, trainingConfigSnapshot };
const emptyProjects = Object.freeze([]);

// Lowercased stem used to pair an image upload with its caption sidecar
// (e.g. `Mira_01.png` and `Mira_01.txt` both resolve to `mira_01`).
function uploadFileStem(name) {
  const base = uploadFileBaseName(name);
  const dotIndex = base.lastIndexOf(".");
  return (dotIndex > 0 ? base.slice(0, dotIndex) : base).toLowerCase();
}

function parseTriggerWords(value) {
  return String(value ?? "")
    .split(",")
    .map((word) => word.trim())
    .filter(Boolean);
}

function triggerPhraseFromText(value) {
  return parseTriggerWords(value).join(", ");
}

function safeSlug(value, fallback = "item") {
  const slug = String(value ?? "")
    .trim()
    .toLowerCase()
    .replace(/[^a-z0-9_-]+/g, "_")
    .replace(/^_+|_+$/g, "")
    .slice(0, 48);
  return slug || fallback;
}

function orderedName(index, prefix) {
  return `${safeSlug(prefix, "item")}_${String(index + 1).padStart(4, "0")}`;
}

// Map a member to its saved dataset item id so a single-image Re-Caption can
// target it after a save. The member's id IS its selection key, so match the
// saved item that resolves to the same key (asset id for library/character
// items, dataset-item key for owned uploads); fall back to display name.
function resolveSavedItemId(dataset, member) {
  const items = dataset?.items ?? [];
  const byKey = items.find((item, index) => datasetItemSelectionKey(dataset, item, index) === member?.id);
  if (byKey) {
    return byKey.id;
  }
  const name = assetDisplayName(member);
  return items.find((item) => assetDisplayName(item) === name)?.id ?? null;
}




function trainingCaptionJobPayload(settings) {
  const mode = settings.mode || "default";
  // Only the default mode sends a prompt: subject-only uses the worker's own prompt (the API
  // refuses a caller prompt alongside it) and trigger-only runs no captioner.
  const captionPrompt = mode === "default" ? String(settings.captionPrompt || buildJoyCaptionPrompt(settings)).trim() : "";
  return {
    captioner: settings.captioner === LOOP_CAPTIONER ? LOOP_CAPTIONER : "joy_caption",
    ...(settings.captioner === LOOP_CAPTIONER && mode !== "triggerOnly" ? { variant: settings.variant } : {}),
    mode,
    // The dialog's trigger words (sc-24829): the API fills them into every item without its own,
    // so trigger-only has words to write and default/subject-only captions get them prepended.
    triggerWords: parseCaptionTriggerWords(settings.triggerWords),
    modelNameOrPath: settings.captioner === LOOP_CAPTIONER
      ? LOOP_UTILITY_REPO
      : String(settings.modelNameOrPath ?? "").trim() || joyCaptionModel,
    recaption: Boolean(settings.recaption),
    requestedGpu: settings.requestedGpu || "auto",
    options: {
      captionType: settings.captionType,
      captionLength: settings.captionLength,
      extraOptions: settings.extraOptions,
      nameInput: String(settings.nameInput ?? "").trim(),
      temperature: boundedNumber(settings.temperature, 0.6, 0, 2),
      topP: boundedNumber(settings.topP, 0.9, 0, 1),
      maxNewTokens: integerFromDraft(settings.maxNewTokens, 256, 1, 1024),
      captionPrompt,
      lowVram: Boolean(settings.lowVram),
    },
  };
}

// Convert a training-sample record into an asset-shaped object that AssetThumbnail
// (via assetUrl) can render. Worker emits {url, relativePath, step, prompt}; we
// translate to either { url } (when relative) or { file: { path } } (when path-
// based) so the shared component renders identically to other thumbnails.
function trainingSampleToAsset(sample, projectId, label, key) {
  if (sample?.url) {
    let relative = sample.url;
    if (sample.url.startsWith(API_BASE_URL)) {
      relative = sample.url.slice(API_BASE_URL.length);
    }
    return { id: key, type: "image", projectId, url: relative, displayName: label };
  }
  if (sample?.relativePath) {
    return {
      id: key,
      type: "image",
      projectId,
      file: { path: sample.relativePath, mimeType: "image/png" },
      displayName: label,
    };
  }
  return null;
}

function trainingSampleIdentity(sample, index) {
  return sample?.relativePath ?? sample?.path ?? sample?.url ?? `${sample?.step ?? "sample"}-${sample?.prompt ?? ""}-${index}`;
}

function allTrainingSamples(job) {
  const samples = Array.isArray(job.result?.trainingSamples) ? job.result.trainingSamples : [];
  const latest = Array.isArray(job.result?.latestTrainingSamples) ? job.result.latestTrainingSamples : [];
  const seen = new Set();
  return [...samples, ...latest].filter((sample, index) => {
    const key = trainingSampleIdentity(sample, index);
    if (seen.has(key)) {
      return false;
    }
    seen.add(key);
    return true;
  });
}

function sampleStepKey(sample, index) {
  const numeric = Number(sample?.step);
  return Number.isFinite(numeric) && numeric > 0 ? `step-${numeric}` : `sample-${index}`;
}

function sampleStepValue(samples, fallbackIndex) {
  const numeric = Number(samples[0]?.step);
  return Number.isFinite(numeric) && numeric > 0 ? numeric : fallbackIndex;
}

// Resolve all training-sample cycles for a job. Each sampling step gets its own
// worker-card section so newer cycles stack above older cycles instead of
// replacing them.
export function trainingSampleGroups(job, projectId) {
  const samples = allTrainingSamples(job);
  const samplePrompts = Array.isArray(job.result?.samplePrompts)
    ? job.result.samplePrompts
    : samplePromptsFromTrigger(job.payload?.plan?.config?.triggerWord);
  const grouped = [];
  const groupsByStep = new Map();
  samples.forEach((sample, index) => {
    const key = sampleStepKey(sample, index);
    if (!groupsByStep.has(key)) {
      const group = { key, firstIndex: index, samples: [] };
      groupsByStep.set(key, group);
      grouped.push(group);
    }
    groupsByStep.get(key).samples.push(sample);
  });

  return grouped
    .map((group, index) => {
      const step = sampleStepValue(group.samples, group.firstIndex);
      return { ...group, chronologicalSampleNumber: index + 1, step };
    })
    .sort((a, b) => b.step - a.step)
    .map((group) => {
      const stepLabel = Number.isFinite(Number(group.samples[0]?.step)) ? ` - Step ${group.samples[0].step}` : "";
      const assets = group.samples.map((sample, index) => {
        const prompt = sample?.prompt ?? samplePrompts[index] ?? `Sample ${index + 1}`;
        return trainingSampleToAsset(
          sample,
          projectId,
          prompt,
          `${job.id}-sample-${group.key}-${trainingSampleIdentity(sample, index)}`,
        );
      }).filter(Boolean);
      return {
        id: `${job.id}-sample-group-${group.key}`,
        label: `Sample #${group.chronologicalSampleNumber}${stepLabel}`,
        assets,
      };
    })
    .filter((group) => group.assets.length);
}

// A live Iris run's holdout validation (sc-25689), re-read while it trains.
function LiveIrisMetrics({ job, token, live = true }) {
  return <IrisRunMetrics metrics={useIrisMetrics(job.id, token, { live })} />;
}

// A stopped Iris run that left a complete checkpoint resumes only through New training's Iris
// resume picker (`resumeFromJobId`): the generic retry refuses a checkpointed Iris run, and Iris
// never takes a retry's `resume`. One stopped before its first checkpoint can only restart from
// step 0, which the retry allows. The saved-runs API reports which (`irisResumable`, from disk).
function isResumableStoppedIrisRun(job) {
  return job.payload?.plan?.target?.kernel === IRIS_TRAINING_KERNEL &&
    ["canceled", "interrupted"].includes(job.status) && job.irisResumable === true;
}

function savedRunTargetId(job) {
  return job?.payload?.plan?.target?.targetId ?? job?.payload?.targetId ?? "";
}

function savedRunDatasetId(job) {
  return job?.payload?.plan?.dataset?.datasetId ?? job?.payload?.datasetId ?? "";
}

// A resume continues the SAME adapter: the API refuses a different network type, and the
// checkpoint's factors fix the rank, alpha, LoKr factor and target modules. Carry them from the
// saved plan into the freshly seeded draft (which holds the target's defaults).
function savedRunAdapterDraft(job) {
  const config = job?.payload?.plan?.config ?? {};
  const advanced = config.advanced ?? {};
  const fields = { networkType: String(advanced.networkType ?? "").trim() || "lora" };
  if (Number.isFinite(config.rank)) fields.rank = String(config.rank);
  if (Number.isFinite(config.alpha)) fields.alpha = String(config.alpha);
  if (Number.isFinite(advanced.decomposeFactor)) fields.decomposeFactor = String(advanced.decomposeFactor);
  if (Array.isArray(advanced.loraTargetModules)) fields.loraTargetModules = loraTargetModulesDraft(advanced.loraTargetModules);
  return fields;
}

function TrainingRunCards({ jobs, projectId, onCancel, onContinueTraining, onRetry, onResumeIris, canResumeIris, onRemove, removing, removeDisabled = false, onPreview, token, completed = false }) {
  return (
      <div className="training-live-list worker-progress-card-stack">
        {jobs.map((job) => {
          const sampleGroups = trainingSampleGroups(job, projectId);
          // Flatten every sample across cycles so the fullscreen preview can page
          // through the whole run rather than just the clicked group.
          const sampleScope = sampleGroups.flatMap((group) => group.assets);
          return (
            <React.Fragment key={job.id}>
              <WorkerProgressCard
                job={job}
                thumbnailsVariant="image-grid"
                thumbnailGroups={sampleGroups}
                expectedThumbnailCount={4}
                onCancel={onCancel}
                onContinueTraining={onContinueTraining}
                onRetry={isResumableStoppedIrisRun(job) ? undefined : onRetry}
                extraActions={(
                  <>
                    {onResumeIris && isResumableStoppedIrisRun(job) ? (
                      canResumeIris?.(job) === false ? (
                        <span className="training-field-hint">This run's training target is no longer available.</span>
                      ) : (
                        <button className="secondary-action" type="button" onClick={() => onResumeIris(job)}>Resume in New training</button>
                      )
                    ) : null}
                    {onRemove ? (
                      <button className="secondary-action danger" type="button" disabled={removeDisabled || removing?.has(job.id)}
                        onClick={() => onRemove(job)}>{removing?.has(job.id) ? "Removing…" : "Remove"}</button>
                    ) : null}
                  </>
                )}
                onThumbnailClick={onPreview ? (asset) => onPreview(asset, sampleScope) : undefined}
              />
              {job.payload?.plan?.target?.kernel === "iris_train" ? <LiveIrisMetrics job={job} token={token} live={!completed} /> : null}
            </React.Fragment>
          );
        })}
      </div>
  );
}

function TrainingLiveProgress(props) {
  if (!props.jobs.length) return null;
  return (
    <section className="training-live-panel" aria-label="Active training progress">
      <div className="training-live-title">
        <div><p className="eyebrow">Runs</p><h3>Training in progress</h3></div>
        <span>{props.jobs.length} active</span>
      </div>
      <TrainingRunCards {...props} />
    </section>
  );
}

// sc-24815: the offer itself. An inline panel rather than a modal — a run finishing
// while the user works elsewhere must not steal the screen, and the question waits in
// Training Studio until it is answered. Names both halves of the link so the user is
// never accepting something they cannot identify.
function TrainedLoraOfferCard({ attaching, error, offer, onAccept, onDecline }) {
  return (
    <section aria-label="Attach trained LoRA" className="trained-lora-offer">
      <div className="trained-lora-offer-copy" role="status">
        <p className="eyebrow">Training complete</p>
        <h3>
          Attach &ldquo;{offer.loraName}&rdquo; to {offer.characterName}?
        </h3>
        <span>
          The adapter is already in your LoRA library. Attaching it links it to {offer.characterName}, so
          Character Studio's test images use it. In Image Studio and Video Studio, add it in the LoRA picker.
        </span>
        {error ? <span className="trained-lora-offer-error">{error}</span> : null}
      </div>
      <div className="trained-lora-offer-actions">
        <button className="primary-action" disabled={attaching} onClick={onAccept} type="button">
          {attaching ? "Attaching…" : `Attach to ${offer.characterName}`}
        </button>
        <button className="secondary-action" disabled={attaching} onClick={onDecline} type="button">
          Not now
        </button>
      </div>
    </section>
  );
}

export function TrainingDataSetsLibrary() {
  return <TrainingStudio mode="datasets" />;
}

export function TrainingStudio({ mode = "training" } = {}) {
  const datasetLibraryMode = mode === "datasets";
  // Back from Help returns to this action (new, continue or RefMod) (E4).
  const restoredAction = useRestoredSubView(trainingStudioHelp, "action");
  const [trainingAction, setTrainingAction] = useState(restoredAction ?? "new");
  // A stopped Iris run picked from Continue training, waiting for its target (and dataset) to be
  // selected before it becomes the draft's `resumeFromJobId`. The picked runs also join the
  // resume picker's choices: a queue-cleared run is no longer in the live `jobs`.
  const [pendingIrisResume, setPendingIrisResume] = useState(null);
  const [irisResumeSources, setIrisResumeSources] = useState([]);
  const {
    activeProject,
    projects = emptyProjects,
    token,
    authenticated = true,
    assets = [],
    attachCharacterLora,
    characters = [],
    gpuOptions = defaultGpuOptions,
    jobs = [],
    jobAction,
    setPreviewAsset,
    importAsset: importAssetRaw,
    trainingDatasets = [],
    trainingDatasetsProjectId,
    trainingDatasetsError = "",
    loadingTrainingDatasets = false,
    refreshTrainingDatasets,
    loadTrainingDataset,
    loadTrainingDatasetReadiness,
    loadTrainingDatasetReadinessProgress,
    setTrainingDatasetItemQualityAck,
    createTrainingDataset,
    uploadTrainingDatasetItem,
    uploadLtxPreparedBundle,
    removeLtxPreparedBundle,
    updateTrainingDataset,
    batchRenameTrainingDataset,
    deleteTrainingDataset,
    moveTrainingDataset,
    createTrainingDatasetCaptionJob,
    createTrainingDatasetParquetImportJob,
    createTrainingDatasetUpscaleJob,
    createTrainingDatasetAnalysisJob,
    createTrainingDatasetFaceAnalysisJob,
    createTrainingDatasetSubjectMaskJob,
    loadTrainingDatasetSubjectMasks,
    uploadTrainingDatasetSubjectMask,
    removeTrainingDatasetSubjectMask,
    smartCropTrainingDataset,
    stripExifTrainingDataset,
    createTrainingJob,
    trainingPresets: trainingPresetsCatalog,
    trainingPresetsError = "",
    trainingTargets: trainingTargetsCatalog,
    trainingTargetsError = "",
    setActiveView,
    studioLaunch,
    loras = [],
    models = [],
    modelCatalogStatus = "ready",
    createModelDownloadJob,
    macCapabilities = DEFAULT_CAPABILITIES,
    registerProjectSwitchGuard,
  } = useAppContext();
  // Memoized (sc-24815): the trained-LoRA offer effect reads it as a dependency, and the
  // bare conditional handed back a fresh `[]` on every render — which the exhaustive-deps
  // rule correctly rejects. Same value, stable identity.
  const datasets = useMemo(
    () => (trainingDatasetsProjectId === activeProject?.id ? trainingDatasets : []),
    [trainingDatasets, trainingDatasetsProjectId, activeProject?.id],
  );
  const datasetsError = trainingDatasetsError;
  const loadingDatasets = loadingTrainingDatasets;
  const onPreview = setPreviewAsset;
  const uploadDatasetItem = uploadTrainingDatasetItem ?? ((file, _projectId, { signal } = {}) => importAssetRaw(file, { throwOnError: true, select: false, signal }));
  const importController = useRef(null);
  const importProject = useRef(activeProject?.id);
  if (importProject.current !== activeProject?.id) {
    importController.current?.abort();
    importProject.current = activeProject?.id;
  }
  useEffect(() => () => importController.current?.abort(), []);
  useEffect(() => { setImportingAssets(false); }, [activeProject?.id]);
  async function uploadDatasetFiles(files, controller, projectId) {
    return uploadFiles(files, (file, signal) => uploadDatasetItem(file, projectId, { signal }), {
      signal: controller.signal,
      onProgress: (done, total) => {
        const message = `Uploading ${done} of ${total}…`;
        setImportProgress(message);
        setDatasetMessage(message);
      },
    });
  }
  const loadDataset = loadTrainingDataset;
  const createDataset = createTrainingDataset;
  const updateDataset = updateTrainingDataset;
  const batchRenameDataset = batchRenameTrainingDataset;
  const createCaptionJob = createTrainingDatasetCaptionJob;
  const trainingPresets = useMemo(
    () => trainingPresetsCatalog?.presets ?? [],
    [trainingPresetsCatalog?.presets],
  );
  const trainingTargets = useMemo(
    () => trainingTargetsCatalog?.targets ?? [],
    [trainingTargetsCatalog?.targets],
  );
  const {
    activeDataset, setActiveDataset, datasetError, setDatasetError, datasetMessage, setDatasetMessage,
    draftName, setDraftName, busyDatasetId, setBusyDatasetId, setUploadedDatasetAssets, savingDataset,
    setSavingDataset, deletingDataset, setDeletingDataset, selectedAssetIds, setSelectedAssetIds,
    associatedCharacterId, setAssociatedCharacterId, captionDraftById, setCaptionDraftById, namedCaptionsById,
    setNamedCaptionsById, holdoutById, setHoldoutById, referenceDraftById, setReferenceDraftById,
    editPairsMode, setEditPairsMode, selectedDatasetId, setSelectedDatasetId, renamePrefix, setRenamePrefix,
    datasetDraftRevisionRef, imageAssets, assetsById, unavailableAssetIds, memberAssets, datasetThumbAsset,
    health, dirty, dirtyRef, activeDatasetIdRef, hasUnsavedDatasetDraft, saveValidity, canSave,
    removeUnavailableAsset, clearDatasetDraft, discardDraft, setItemReferences, updateCaption
  } = useDatasetDraft({ activeProject, assets });
  const [movingDataset, setMovingDataset] = useState(false);
  // SW-7466: the dataset a draft's first save created. The editor keeps its large-viewer controller
  // (and an open viewer) across that save, since the user did not open another dataset.
  const [savedDraft, setSavedDraft] = useState(null);
  const moveDatasetGuardRef = useRef(false);
  const destinationWorkspaces = useMemo(() => projects.filter((project) => project.id !== activeProject?.id), [projects, activeProject?.id]);
  const [importingAssets, setImportingAssets] = useState(false);
  const [importProgress, setImportProgress] = useState("");
  function cancelDatasetImport() {
    importController.current?.abort();
    setImportingAssets(false);
    setImportProgress("");
    setDatasetMessage("Import cancelled.");
  }
  const [addDialogOpen, setAddDialogOpen] = useState(false);
  // Guards the async gap between the delete click and the confirm resolving, so a
  // double-click can't fire two DELETEs before `deletingDataset` disables the button.
  const deleteDatasetGuardRef = useRef(false);
  const openDatasetRef = useRef(null);
  // Every open owns a monotonic generation. A refresh reload is allowed to commit only
  // if the draft it started from is still current after its second await.
  const datasetLoadGenerationRef = useRef(0);
  const handledDatasetJobsRef = useRef(new Set());
  // sc-24815: the "attach this trained LoRA to <character>" offer. An answer is recorded
  // twice — per project in localStorage (survives a reload) and in this Map (survives a
  // blocked or quota-limited store) — and every check unions the two through
  // mergeTrainedLoraOfferDecisions rather than trusting a snapshot. The offer itself is
  // state rather than a derived value so a second run finishing cannot replace a question
  // the user is still reading.
  const trainedLoraDecisionsRef = useRef(new Map());
  const attachingTrainedLoraRef = useRef(false);
  const [trainedLoraOffer, setTrainedLoraOffer] = useState(null);
  const [attachingTrainedLora, setAttachingTrainedLora] = useState(false);
  // Keyed by the job it failed for, so a failure can never caption a different offer —
  // one that replaced it after another window answered, or one in the project the user
  // switched to while the attach was in flight.
  const [trainedLoraOfferError, setTrainedLoraOfferError] = useState(null);
  // Bumped whenever an answer is recorded (here or in another window). Answers live in a
  // ref and in storage, neither of which re-runs the offer effect, so without this a
  // decline would leave the next undecided run hidden until unrelated state changed.
  const [trainedLoraDecisionRevision, setTrainedLoraDecisionRevision] = useState(0);
  // Dataset Doctor readiness report (sc-6534), fetched server-side over the saved
  // dataset. `null` until the first fetch resolves; the loading flag keeps badges in
  // a neutral "not assessed" state rather than flashing green while a fetch is in flight.
  const [readiness, setReadiness] = useState(null);
  const [readinessLoading, setReadinessLoading] = useState(false);
  const [readinessProgress, setReadinessProgress] = useState(null);
  // Bumped after a per-image override write (sc-6534) to re-fetch readiness — an ack is a metadata
  // write that doesn't change the dataset version, so it isn't caught by the version-keyed effect.
  const [readinessRefreshTick, setReadinessRefreshTick] = useState(0);
  const [captionTriggerWords, setCaptionTriggerWords] = useState("");
  // Open caption settings dialog: null | { type: "all" } | { type: "item", member }.
  const [captionDialog, setCaptionDialog] = useState(null);
  const [captioning, setCaptioning] = useState(false);
  const [renaming, setRenaming] = useState(false);
  const [captionSettings, setCaptionSettings] = useState(defaultCaptionSettings);
  const [selectedTargetId, setSelectedTargetId] = useState("");
  const [selectedPresetId, setSelectedPresetId] = useState("");
  const [customizedConfigFields, setCustomizedConfigFields] = useState(new Set());
  const [configDraft, setConfigDraft] = useState({});
  const [showAdvancedConfig, setShowAdvancedConfig] = useState(false);
  const [configSnapshot, setConfigSnapshot] = useState(null);
  const [configMessage, setConfigMessage] = useState("");
  const [configError, setConfigError] = useState("");
  const [configTriggerFollowsCaptions, setConfigTriggerFollowsCaptions] = useState(true);
  // Sample prompts default to the trigger-derived set and track the trigger phrase
  // until the user edits them (sc-8671), mirroring configTriggerFollowsCaptions.
  const [configPromptsFollowTrigger, setConfigPromptsFollowTrigger] = useState(true);
  const [submittingJob, setSubmittingJob] = useState(false);
  const queuedTrainingRequestRef = useRef(null);
  const trainingSubmissionEpochRef = useRef(0);
  // Subject masks (sc-2126): the saved dataset's /subject-masks report (coverage + per-image status),
  // refetched on dataset version / mask-job completion, replaced by an upload's response.
  const [subjectMasks, setSubjectMasks] = useState(null);
  // The config-draft basis, keyed on (target, dataset, default-preset). Value-preserving
  // across an async trainingPresets load (sc-11970): a preset-only basis flip no longer
  // wipes the user's config edits. See the basis effect below.
  const configBasisRef = useRef({ targetId: "", datasetId: "", presetId: "" });
  // Live mirror of customizedConfigFields so the basis effect can read the current set
  // without listing it as a dependency (which would re-run the effect on every keystroke).
  const customizedConfigFieldsRef = useRef(customizedConfigFields);
  customizedConfigFieldsRef.current = customizedConfigFields;

  // Per-thumbnail readiness, keyed by the same selection id the caption grid renders
  // under (sc-6534). An absent entry means "not assessed yet" — never silently good.
  const readinessByKey = useMemo(() => readinessBySelectionKey(activeDataset, readiness), [activeDataset, readiness]);
  // Train is disabled only when a saved report exists and is genuinely Blocked (too few
  // images / a fatal flag). Bias to warn: no report or a warning gate never hard-blocks.
  const readinessBlocksTraining = trainBlockedByReadiness(readiness);
  // Both jobs mutate the saved dataset asynchronously. Refresh captions just like imported
  // images, rather than leaving the editor's pre-job draft ready to overwrite the results.
  const completedDatasetJobs = useMemo(
    () =>
      jobs.filter(
        (job) =>
          ["dataset_parquet_import", "training_caption"].includes(job.type) &&
          job.status === "completed" &&
          job.payload?.datasetId === activeDataset?.id &&
          (!job.projectId || job.projectId === activeProject?.id),
      ),
    [jobs, activeDataset?.id, activeProject?.id],
  );
  const completedDatasetJob = completedDatasetJobs[0];
  // The newest completed subject-mask job for this dataset (sc-2126): its id keys the mask-report
  // refetch, so the editor picks up masks the moment the worker finishes.
  const completedSubjectMaskJobId = useMemo(
    () =>
      jobs.find(
        (job) =>
          job.type === "dataset_subject_mask" &&
          job.status === "completed" &&
          job.payload?.datasetId === activeDataset?.id,
      )?.id ?? "",
    [jobs, activeDataset?.id],
  );
  // One refresh covers all finished writes. Include every id so a job finishing out of
  // order still invalidates the editor even when the newest-created job was already handled.
  const completedDatasetJobId = completedDatasetJobs.map((job) => job.id).sort().join(",");
  const completedDatasetJobType = completedDatasetJob?.type;
  const completedDatasetJobCount = completedDatasetJobType === "training_caption"
    ? completedDatasetJob?.result?.captionedItemCount
    : completedDatasetJob?.result?.importedItemCount;
  const displayedCaptionPrompt = captionSettings.captionPrompt || buildJoyCaptionPrompt(captionSettings);
  // JoyCaption model provisioning (sc-5620): the native captioner has no auto-download (unlike
  // the torch path), so on a gated Mac a missing model would just fail the queued caption job.
  // Surface a download affordance in the caption dialog instead. Mac-gated because Windows/Linux
  // torch still auto-downloads (missing ≠ broken there); scoped to the default/cataloged model.
  const captionModel = useMemo(
    () => models.find((entry) => entry.id === JOY_CAPTION_MODEL_ID),
    [models],
  );
  const loopCaptionModel = loopUtilityModel(models);
  const selectedCaptionModel = String(captionSettings.modelNameOrPath ?? "").trim() || joyCaptionModel;
  const captionModelMissing =
    activeGatingBackend(macCapabilities) === "mlx" &&
    captionModel?.installState === "missing" &&
    selectedCaptionModel === joyCaptionModel;
  const captionModelSizeLabel = useMemo(() => {
    const bytes = Number(captionModel?.downloadSizeBytes);
    return formatDecimalGb(bytes, "");
  }, [captionModel?.downloadSizeBytes]);
  const onDownloadCaptionModel = captionModel && typeof createModelDownloadJob === "function"
    ? () => createModelDownloadJob(captionModel)
    : undefined;
  const firstTarget = trainingTargets[0] ?? null;
  // Served backend training-kernel gating: disable any target whose kernel is absent from the
  // active backend's served trainer set and snap off it.
  const macTargetBlocked = (target) => trainingKernelBlocked(macCapabilities, target?.kernel);
  const targetBlockedLabel = () =>
    activeGatingBackend(macCapabilities) === "candle"
      ? " — Apple Silicon only"
      : " — not on Mac (Cuda only)";
  // Model-availability gate (sc-5947): training needs a trainable target whose base model is
  // downloaded. A target's base counts as missing only when it's present in the catalog AND
  // installState === "missing" (so a thin test context with no `models` stays ready, and a real
  // install reads the true state). Only gated when targets exist but every trainable base is
  // missing — a target-registry error keeps its own "registry unavailable" message.
  const usableTrainingTargets = trainingTargets.filter((target) => !macTargetBlocked(target));
  // Readiness + the install offer track the tier LoRA training actually needs — a dedicated `training`
  // variant, packed `q4` for LTX QLoRA, or else dense `bf16` for a quant-matrix base —
  // not merely whichever inference tier happens to be installed. Resolution lives in the
  // pure, unit-tested `trainingBase.js` (sc-8966). A non-matrix base (z-image / sdxl) uses its default tier.
  const trainingBaseMissing = (target) => {
    const base = models.find((item) => item.id === target?.baseModel);
    return Boolean(base) && trainingBaseState(base) === "missing";
  };
  const trainingReady =
    usableTrainingTargets.length === 0 ||
    usableTrainingTargets.some((target) => !trainingBaseMissing(target));
  const trainingBaseIds = new Set(usableTrainingTargets.map((target) => target.baseModel).filter(Boolean));
  const trainingOffers = useMemo(
    () =>
      (models ?? []).filter(
        (item) => trainingBaseIds.has(item.id) && trainingBaseState(item) === "missing",
      ),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [models, macCapabilities, [...trainingBaseIds].join("|")],
  );
  // Install the DENSE bf16 tier for a quant-matrix training base (else the default tier). Mirrors the
  // Models-page tier picker's `createModelDownloadJob(model, { variant })` (sc-8509).
  const installTrainingBase = (model, options = {}) =>
    createModelDownloadJob(model, { variant: trainingBaseTier(model), ...options });
  const trainingDownloadJobs = useMemo(
    () => (jobs ?? []).filter((job) => job.type === "model_download"),
    [jobs],
  );
  // The most ordered references one edit-pair item may carry across the trainable targets (the
  // model's own `maxReferenceAssets`, capped by the target contract — Qwen Image 2.1: 10). 0 hides
  // the dataset editor's edit-pair affordances (sc-24161).
  const datasetReferenceLimit = datasetReferenceCap(usableTrainingTargets, models);
  // SW-7508: a data set records no training target, and Data Sets has no target picker, so holdout
  // (an Iris generation split) is offered while an Iris generation target is usable on this
  // machine, the same way the Iris depth and restoration extras are offered on every image set.
  const irisHoldoutAvailable = usableTrainingTargets.some(isIrisGenerationTarget);
  const selectedTarget = useMemo(
    () => trainingTargets.find((target) => target.id === selectedTargetId) ?? firstTarget,
    [firstTarget, selectedTargetId, trainingTargets],
  );
  useEffect(() => {
    if (selectedTarget && macTargetBlocked(selectedTarget)) {
      const fallback = trainingTargets.find((target) => !macTargetBlocked(target));
      if (fallback) setSelectedTargetId(fallback.id);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [selectedTarget?.id, trainingTargets, macCapabilities]);
  const targetPresets = useMemo(
    () => presetsForTarget(trainingPresets, selectedTarget?.id),
    [selectedTarget?.id, trainingPresets],
  );
  const selectedPreset = useMemo(
    () => targetPresets.find((preset) => preset.id === selectedPresetId) ?? defaultPresetForTarget(targetPresets, selectedTarget?.id),
    [selectedPresetId, selectedTarget?.id, targetPresets],
  );
  // Quality tiers come from the preset registry, not from the target's limits: a tier
  // only exists if a sibling preset carries it, so the picker can never offer an
  // unreachable value (sc-10483).
  const qualityTiers = useMemo(
    () => qualityTiersForPreset(targetPresets, selectedPreset),
    [selectedPreset, targetPresets],
  );
  const outputScopes = rangeOptions(selectedTarget?.limits, "outputScopes");
  const resolutionOptions = rangeOptions(selectedTarget?.limits, "resolutions");
  const visibleResolutionOptions =
    configDraft.resolution && !resolutionOptions.map(String).includes(String(configDraft.resolution))
      ? [...resolutionOptions, configDraft.resolution]
      : resolutionOptions;
  const optimizerOptions = rangeOptions(selectedTarget?.limits, "optimizers");
  const optimizerSelectOptions = optimizerOptions.length ? optimizerOptions : defaultOptimizerOptions;
  const visibleOptimizerOptions =
    configDraft.optimizer && !optimizerSelectOptions.includes(configDraft.optimizer)
      ? [...optimizerSelectOptions, configDraft.optimizer]
      : optimizerSelectOptions;
  // Network type: only render the picker when the target advertises a real choice
  // (more than just lora). LoKr targets gain the picker + the LoKr factor field.
  const networkTypeOptions = rangeOptions(selectedTarget?.limits, "networkTypes");
  const showNetworkType = networkTypeOptions.length > 1;
  // SW-7103: the base tier picker, only on targets that advertise `limits.baseTiers`.
  const baseTierOptions = rangeOptions(selectedTarget?.limits, "baseTiers");
  const isLokrNetwork = asText(configDraft.networkType).trim() === "lokr";
  // sc-14056 — the full base fine-tune. Not an adapter: it trains every base weight. Gradient
  // (activation) checkpointing has no full-tune implementation yet (sc-14989) and the engine hard-
  // errors rather than ignoring the flag, so the worker clears it for a full run. Hide the checkbox
  // here and say why, so the override is visible rather than a silent drop of a checked box.
  // sc-15036: one shared predicate with `outputKindLabel`, so what the panel LABELS the run and
  // what it hides for the run can never disagree about which runs are full fine-tunes.
  const isFullFinetune = isFullFinetuneNetworkType(configDraft.networkType);
  // Served training-capability gating: disable LoKr on Wan targets when the active backend
  // reports `lokrOnWanSupported === false`.
  const macLokrOnWanBlocked = lokrOnWanBlocked(macCapabilities, selectedTarget?.kernel);
  useEffect(() => {
    if (macLokrOnWanBlocked && isLokrNetwork) {
      updateConfigDraft("networkType", "lora");
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [macLokrOnWanBlocked, isLokrNetwork]);
  const lrSchedulerLimitOptions = rangeOptions(selectedTarget?.limits, "lrSchedulers");
  const lrSchedulerSelectOptions = lrSchedulerLimitOptions.length ? lrSchedulerLimitOptions : lrSchedulerOptions;
  const visibleLrSchedulerOptions =
    configDraft.lrScheduler && !lrSchedulerSelectOptions.includes(configDraft.lrScheduler)
      ? [...lrSchedulerSelectOptions, configDraft.lrScheduler]
      : lrSchedulerSelectOptions;
  // De-distill training adapter (Z-Image-Turbo, MiniMax-H3-Image): show the version selector
  // only when the resolved config declares a trainingAdapterRepo; its versions are that repo's.
  const showTrainingAdapter = Boolean(asText(configDraft.trainingAdapterRepo).trim());
  const trainingAdapter = trainingAdapterFor(configDraft);
  const adapterVersionOptions = trainingAdapterVersionOptions(configDraft);
  const visibleTrainingAdapterVersions =
    configDraft.trainingAdapterVersion && !adapterVersionOptions.includes(configDraft.trainingAdapterVersion)
      ? [...adapterVersionOptions, configDraft.trainingAdapterVersion]
      : adapterVersionOptions;
  const activeTrainingJobs = useMemo(
    () =>
      jobs
        .filter((job) => job.type === "lora_train" && job.projectId === activeProject?.id && !terminalStatuses.has(job.status))
        .slice(0, 3),
    [activeProject?.id, jobs],
  );
  // Saved-run history reloads when a run finishes or stops, and when a resume queues a new
  // run (which supersedes the stopped one). A running job's progress ticks change only its
  // updatedAt, so a live run is keyed by status alone.
  const savedTrainingRefreshKey = useMemo(
    () => jobs
      .filter((job) => job.type === "lora_train" && job.projectId === activeProject?.id)
      .map((job) => (terminalStatuses.has(job.status) ? `${job.id}:${job.status}:${job.updatedAt}` : `${job.id}:${job.status}`))
      .join("|"),
    [activeProject?.id, jobs],
  );
  const gpuOptionsKey = gpuOptions.join("\u0000");
  // One call decides both whether Start training may fire and what the panel says about
  // why it may not, so the two cannot drift apart (epic 10644). Only broken values earn
  // a chip: an unfilled field is visible in the form, and the "Needs input" pill carries
  // it (sc-10492 → sc-10501).
  // Preprocessor models a ControlNet run needs (epic 10159). Only `control_branch` targets render a
  // condition at all, and only the pose kind needs DWPose — canny and depth are pure image math in
  // the worker with no weights. Keyed off the target's own declared control type rather than a
  // hardcoded assumption, so a target that later declares canny/depth asks for nothing.
  //
  // The resolver is cache-only since epic 17625, so "not installed" is a job-time failure rather
  // than a mid-run download: it has to gate Start training, not merely warn.
  const controlType =
    selectedTarget?.defaults?.advanced?.controlType ?? selectedTarget?.limits?.controlTypes?.[0] ?? "pose";
  const missingControlModels = useMemo(() => {
    if (selectedTarget?.outputKind !== "control_branch" || controlType !== "pose") {
      return [];
    }
    return missingRequiredModels(models, [POSE_DETECT_MODEL_ID]);
  }, [models, selectedTarget?.outputKind, controlType]);
  // The de-distill training adapter the selected version needs (sc-25213). The worker resolves it
  // from the installed library only, so a missing one gates Start and the panel offers the download.
  const trainingAdapterId = showTrainingAdapter ? trainingAdapterModelId(configDraft) : null;
  const missingTrainingAdapterModels = useMemo(
    () => (trainingAdapterId ? missingRequiredModels(models, [trainingAdapterId]) : []),
    [models, trainingAdapterId],
  );
  // sc-2124: images without a subject mask are segmented with SAM3 when a masked run starts, so a
  // run that must generate any needs the SAM3 Person Segmenter installed — the API refuses it
  // otherwise. It gates Start (on the mask technique's field) and the panel offers the download.
  const subjectMasksToGenerate =
    Boolean(subjectMaskConsumerField(configDraft, selectedTarget)) &&
    Boolean(subjectMaskCoverage(subjectMasks)?.ungenerated);
  const missingSubjectSegmenterModels = useMemo(
    () => (subjectMasksToGenerate ? missingRequiredModels(models, [SUBJECT_SEGMENTER_MODEL_ID]) : []),
    [models, subjectMasksToGenerate],
  );
  // A base whose licence binds the adapters trained from it (Qwen Image 2.1, epic 24107 E12) shows
  // its notice in the panel and holds Start training until the user accepts it. The acceptance is
  // remembered per target (fails closed when storage is unavailable) and asserted on the submit.
  const selectedTargetLicense = trainingTargetLicense(selectedTarget);
  const [licenseAcks, setLicenseAcks] = useState({});
  const licenseTargetId = selectedTarget?.id ?? "";
  const licenseAcknowledged = Boolean(
    selectedTargetLicense &&
      (licenseAcks[licenseTargetId] ?? readLicenseAck(trainingLicenseAckKey(licenseTargetId))),
  );
  const setLicenseAcknowledged = (acknowledged) => {
    if (!licenseTargetId) return;
    writeLicenseAck(trainingLicenseAckKey(licenseTargetId), acknowledged);
    setLicenseAcks((acks) => ({ ...acks, [licenseTargetId]: acknowledged }));
  };
  const configContext = useMemo(
    () => ({
      activeDataset,
      selectedTarget,
      datasetNotReady: readinessBlocksTraining,
      missingControlModels,
      missingTrainingAdapterModels,
      // Subject-masked loss (sc-24828) needs a mask on every image: an empty one gates Start, and
      // ungenerated ones do while the segmenter that generates them is missing.
      subjectMaskReport: subjectMasks,
      subjectSegmenterMissing: missingSubjectSegmenterModels.length > 0,
      licenseAcknowledged,
      models,
    }),
    [
      activeDataset,
      selectedTarget,
      readinessBlocksTraining,
      missingControlModels,
      missingTrainingAdapterModels,
      subjectMasks,
      missingSubjectSegmenterModels,
      licenseAcknowledged,
      models,
    ],
  );
  const configValidity = useValidation(configValidation, configDraft, configContext);
  // Build the same body used by Start training while the user edits. Dataset readiness,
  // installation and licence checks remain live server-owned gates.
  let trainingRequest = null;
  if (selectedTarget && activeDataset) {
    try {
      const snapshot = trainingConfigSnapshot({
        activeDataset, configDraft, selectedPreset, selectedTarget, dryRun: false,
        trainingLane: trainingLaneFromCapabilities(macCapabilities),
      });
      trainingRequest = {
        targetId: snapshot.targetId, datasetId: snapshot.datasetId,
        datasetVersion: snapshot.datasetVersion, presetId: snapshot.presetId,
        presetVersion: snapshot.presetVersion, outputName: snapshot.outputName,
        dryRun: false, config: snapshot.config,
        ...(selectedTargetLicense ? { licenseAcknowledged: licenseAcknowledged === true } : {}),
      };
    } catch { /* The existing draft validation and server retain the gate. */ }
  }
  const trainingFeedback = usePortableFeedback("training", trainingRequest, selectedTarget, Boolean(trainingRequest));
  const trainingRequestKey = trainingRequest ? JSON.stringify(trainingRequest) : null;
  const trainingRefusal = trainingFeedback?.state === "invalid" ? trainingFeedback.refusal : null;

  // Iris-3B (sc-25685): the previous runs a new run can resume / start from, the dataset's caption
  // field names, the active lane for the declared memory floor, and the data-walk preflight.
  const irisObjectiveSelected = irisObjective(selectedTarget);
  const irisSelected = irisObjectiveSelected === "generation";
  const irisDataWalk = useIrisDataWalk({
    enabled: irisSelected,
    targetId: selectedTarget?.id,
    items: activeDataset?.items?.length ?? 0,
    batchSize: Number(configDraft.batchSize),
    token,
  });
  // sc-25689: the official stage presets, the pre-launch plan check of the config as it would be
  // submitted, and the parent run's holdout validation.
  const irisPresets = useIrisStagePresets(irisSelected, token);
  const irisPlanConfig = useMemo(() => {
    if (!irisSelected || !activeDataset || !selectedTarget) return null;
    try {
      return trainingConfigSnapshot({ activeDataset, configDraft, selectedPreset, selectedTarget, trainingLane: trainingLaneFromCapabilities(macCapabilities) }).config;
    } catch {
      return null;
    }
  }, [irisSelected, activeDataset, configDraft, selectedPreset, selectedTarget, macCapabilities]);
  const irisPlanCheck = useIrisPlanCheck({ enabled: irisSelected, targetId: selectedTarget?.id, config: irisPlanConfig, token });
  const irisResumeMetrics = useIrisMetrics(irisSelected ? configDraft.resumeFromJobId : "", token);
  const irisRunPool = useMemo(
    () => [...jobs, ...irisResumeSources.filter((saved) => !jobs.some((job) => job.id === saved.id))],
    [jobs, irisResumeSources],
  );
  const irisContext = useMemo(() => {
    if (irisSelected) {
      return {
        previousRuns: irisPreviousRuns(irisRunPool, { projectId: activeProject?.id }),
        fullRuns: irisPreviousRuns(irisRunPool, { projectId: activeProject?.id, fullOnly: true }),
        captionFieldOptions: irisCaptionFieldOptions(activeDataset),
        trainingLane: trainingLaneFromCapabilities(macCapabilities),
        dataWalk: irisDataWalk,
        presets: irisPresets,
        planCheck: irisPlanCheck,
        resumeMetrics: irisResumeMetrics,
        applyPreset: (preset) =>
          preset &&
          setConfigDraft((current) =>
            configDraftFromTarget(selectedTarget, activeDataset, gpuOptions, current.triggerWord ?? "", preset, current),
          ),
      };
    }
    // Depth / restoration (sc-25687 / sc-25688): previous runs of the same task, the restoration
    // training-only resources still to install, and the pre-launch dataset check of THIS config.
    if (!irisObjectiveSelected) return {};
    return {
      previousRuns: irisPreviousRuns(irisRunPool, { projectId: activeProject?.id, baseModel: selectedTarget.baseModel }),
      trainingLane: trainingLaneFromCapabilities(macCapabilities),
      missingResources: missingRequiredModels(models, irisTrainingResourceIds(selectedTarget)),
      checkDataset: () =>
        checkIrisDataset(
          {
            projectId: activeProject?.id,
            datasetId: activeDataset?.id,
            targetId: selectedTarget.id,
            config: trainingConfigSnapshot({ activeDataset, configDraft, selectedPreset, selectedTarget, trainingLane: trainingLaneFromCapabilities(macCapabilities) }).config,
          },
          { token },
        ),
    };
  }, [
    irisSelected, irisObjectiveSelected, irisRunPool, activeProject?.id, activeDataset, macCapabilities, irisDataWalk,
    models, selectedTarget, selectedPreset, configDraft, token,
    irisPresets, irisPlanCheck, irisResumeMetrics, gpuOptions,
  ]);

  // The dataset's character kind (person/style/object) — refines the readiness kind
  // and thus the blur floor. "" when the dataset isn't tied to a character.
  const datasetCharacterType = useMemo(
    () => characters.find((character) => character.id === associatedCharacterId)?.type ?? "",
    [characters, associatedCharacterId],
  );
  // Readiness query string. Blur/exposure are measured at the training bucket and the
  // blur floor varies by kind, so the chosen resolution + target tags + character kind
  // are threaded in — otherwise the badges would describe a different bucket than the
  // user trains at (sc-6534). All optional; the server falls back to per-kind defaults.
  const readinessQuery = useMemo(
    () =>
      readinessQueryParams({
        resolution: configDraft.resolution,
        recommendedFor: selectedTarget?.recommendedFor ?? selectedPreset?.recommendedFor ?? [],
        characterType: datasetCharacterType,
      }),
    [configDraft.resolution, selectedTarget?.recommendedFor, selectedPreset?.recommendedFor, datasetCharacterType],
  );
  // A report describes one dataset; never leave the previous one's on screen while the next loads.
  useEffect(() => setReadiness(null), [activeDataset?.id]);
  // Fetch the readiness report for the SAVED dataset whenever the saved version or the
  // training context changes. Kept entirely off the save-gate path: the first (uncached)
  // pass decodes every image, so a slow assessment must never block editing or saving.
  useEffect(() => {
    const projectId = activeProject?.id;
    const datasetId = activeDataset?.id;
    if (!projectId || !datasetId || activeDataset.modality === "video" || typeof loadTrainingDatasetReadiness !== "function") {
      setReadiness(null);
      setReadinessLoading(false);
      return undefined;
    }
    const controller = new AbortController();
    setReadinessLoading(true);
    loadTrainingDatasetReadiness(datasetId, readinessQuery, projectId, { signal: controller.signal })
      .then((report) => {
        if (controller.signal.aborted) {
          return;
        }
        setReadiness(report ?? null);
        setReadinessLoading(false);
      })
      .catch((err) => {
        if (isAbortError(err) || controller.signal.aborted) {
          return;
        }
        // Readiness is advisory — a failed assessment must not surface as a hard error
        // or block training; just drop back to "not assessed".
        setReadiness(null);
        setReadinessLoading(false);
      });
    return () => controller.abort();
  }, [
    activeProject?.id,
    activeDataset?.id,
    activeDataset?.version,
    activeDataset?.modality,
    readinessQuery,
    readinessRefreshTick,
    loadTrainingDatasetReadiness,
  ]);

  // While a check runs, poll how far it has got. A dataset that was measured before answers well
  // inside the first interval and never polls.
  useEffect(() => {
    const projectId = activeProject?.id;
    const datasetId = activeDataset?.id;
    setReadinessProgress(null);
    if (
      !readinessLoading || !projectId || !datasetId ||
      typeof loadTrainingDatasetReadinessProgress !== "function"
    ) {
      return undefined;
    }
    const controller = new AbortController();
    const timer = setInterval(() => {
      loadTrainingDatasetReadinessProgress(datasetId, projectId, { signal: controller.signal })
        .then((progress) => {
          if (!controller.signal.aborted) {
            setReadinessProgress(progress);
          }
        })
        // Progress is decoration on a check that reports its own outcome.
        .catch(() => {});
    }, 1000);
    return () => {
      clearInterval(timer);
      controller.abort();
    };
  }, [activeProject?.id, activeDataset?.id, readinessLoading, loadTrainingDatasetReadinessProgress]);

  // Subject-mask report for the SAVED dataset (sc-2126). Advisory like readiness: a failed fetch
  // drops back to "no masks yet" rather than blocking editing.
  useEffect(() => {
    const projectId = activeProject?.id;
    const datasetId = activeDataset?.id;
    if (!projectId || !datasetId || typeof loadTrainingDatasetSubjectMasks !== "function") {
      setSubjectMasks(null);
      return undefined;
    }
    const controller = new AbortController();
    loadTrainingDatasetSubjectMasks(datasetId, projectId, { signal: controller.signal })
      .then((report) => {
        if (!controller.signal.aborted) {
          setSubjectMasks(report ?? null);
        }
      })
      .catch((err) => {
        if (!isAbortError(err) && !controller.signal.aborted) {
          setSubjectMasks(null);
        }
      });
    return () => controller.abort();
  }, [
    activeProject?.id,
    activeDataset?.id,
    activeDataset?.version,
    completedSubjectMaskJobId,
    loadTrainingDatasetSubjectMasks,
  ]);

  // Dismiss/undo a single quality finding on an image (sc-6534). The endpoint replaces the item's
  // full dismissed-check set, so we send the next set derived from the readiness entry, then refetch.
  async function toggleItemQualityAck(entry, check, dismissed) {
    if (!activeDataset?.id || !entry?.itemId || typeof setTrainingDatasetItemQualityAck !== "function") {
      return;
    }
    const checks = nextDismissedChecks(entry, check, dismissed);
    const item = activeDataset.items?.find((candidate) => candidate.id === entry.itemId);
    if (!item?.contentHash) {
      setDatasetError("Refresh the dataset before dismissing this finding.");
      return;
    }
    try {
      await setTrainingDatasetItemQualityAck(activeDataset.id, entry.itemId, checks, {
        expectedContentHash: item.contentHash,
        expectedCaptionHash: await captionHash(item.caption?.text ?? ""),
      });
      setReadinessRefreshTick((tick) => tick + 1);
    } catch (err) {
      setDatasetError(err.message);
    }
  }

  useEffect(() => {
    queuedTrainingRequestRef.current = null;
    trainingSubmissionEpochRef.current += 1;
    setActiveDataset(null);
    setDatasetError("");
    setDatasetMessage("");
    setDraftName("");
    setSelectedAssetIds([]);
    setUploadedDatasetAssets([]);
    setSelectedDatasetId("");
    setRenamePrefix("");
    setCaptionTriggerWords("");
    setCaptionDraftById({});
    setReferenceDraftById({});
    setEditPairsMode(false);
    setCaptionSettings(defaultCaptionSettings);
    setSelectedPresetId("");
    setCustomizedConfigFields(new Set());
    setConfigDraft({});
    setConfigSnapshot(null);
    setConfigMessage("");
    setConfigError("");
    setConfigTriggerFollowsCaptions(true);
    setConfigPromptsFollowTrigger(true);
    configBasisRef.current = { targetId: "", datasetId: "", presetId: "" };
  }, [activeProject?.id, setActiveDataset, setCaptionDraftById, setDatasetError, setDatasetMessage,
  setDraftName, setEditPairsMode, setReferenceDraftById, setRenamePrefix, setSelectedAssetIds,
  setSelectedDatasetId, setUploadedDatasetAssets]);

  // sc-2022: open a dataset requested from elsewhere (Character Studio's
  // "Open" action hands off via studioLaunch). Keyed on the launch id so a
  // repeat request for the same dataset re-opens it.
  useEffect(() => {
    if (!datasetLibraryMode || studioLaunch?.view !== "LibraryDataSets" || !studioLaunch?.datasetId) {
      return;
    }
    if (studioLaunch.datasetId !== selectedDatasetId) {
      openDatasetRef.current?.(studioLaunch.datasetId);
    }
    // A persistent launch is one-shot by launch id; selection changes must not reopen the old dataset.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [datasetLibraryMode, studioLaunch?.id]);

  // SW-6062: open the RefMod action when another studio asks for it (one-shot by launch id).
  useEffect(() => {
    if (!datasetLibraryMode && studioLaunch?.view === "Train" && studioLaunch?.action === "refmod") {
      setTrainingAction("refmod");
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [datasetLibraryMode, studioLaunch?.id]);

  useEffect(() => {
    // An immediate per-item extras action (LTX bundle, Iris sidecar) folds only that item's extras
    // into the dataset: the unsaved drafts stay (SW-7468).
    if (isDatasetItemExtrasMerge(activeDataset)) return;
    const datasetTriggerPhrase = triggerPhraseFromText(activeDataset?.name);
    // Seed caption drafts from the (re)loaded dataset; switching datasets or
    // saving (which swaps activeDataset) resets edits to the persisted state.
    setCaptionDraftById(captionDraftsFromDataset(activeDataset));
    setReferenceDraftById(referenceDraftsFromDataset(activeDataset));
    setRenamePrefix(safeSlug(activeDataset?.name, "item"));
    setCaptionTriggerWords(datasetTriggerPhrase);
    setCaptionSettings((current) => ({ ...current, nameInput: datasetTriggerPhrase, triggerWords: datasetTriggerPhrase }));
  }, [activeDataset, setCaptionDraftById, setReferenceDraftById, setRenamePrefix]);

  useEffect(() => {
    if (!selectedTargetId && firstTarget?.id) {
      setSelectedTargetId(firstTarget.id);
    }
  }, [firstTarget?.id, selectedTargetId]);

  useEffect(() => {
    if (!selectedTarget) {
      if (configBasisRef.current.targetId) {
        configBasisRef.current = { targetId: "", datasetId: "", presetId: "" };
        setConfigDraft({});
      }
      return;
    }
    const defaultPreset = defaultPresetForTarget(trainingPresets, selectedTarget.id);
    const nextBasis = {
      targetId: selectedTarget.id,
      datasetId: activeDataset?.id ?? "",
      presetId: defaultPreset?.id ?? "",
    };
    const customizedFields = customizedConfigFieldsRef.current;
    const decision = configReseedDecision(configBasisRef.current, nextBasis, customizedFields.size);
    if (decision === "noop") {
      return;
    }
    configBasisRef.current = nextBasis;
    if (decision === "merge") {
      // The trainingPresets catalog resolved async AFTER the user tweaked config (sc-11970).
      // Re-seed only the fields they did NOT customize from the now-available default preset,
      // preserving their edits + the customized-field set. Do NOT reset the follow-flags or
      // clear the customized set — that would discard genuine user input on a catalog load.
      setSelectedPresetId((currentId) => currentId || (defaultPreset?.id ?? ""));
      setConfigDraft((current) => {
        const seeded = configDraftFromTarget(
          selectedTarget,
          activeDataset,
          gpuOptions,
          current.triggerWord || triggerPhraseFromText(activeDataset?.name),
          defaultPreset,
          { outputName: current.outputName },
        );
        return mergeCustomizedConfigDraft(seeded, current, customizedFields);
      });
      setConfigSnapshot(null);
      return;
    }
    // "seed": a genuine target/dataset switch (or a preset resolve with no pending edits) —
    // safe to (re)seed the whole draft from the target + default preset.
    setSelectedPresetId(defaultPreset?.id ?? "");
    setCustomizedConfigFields(new Set());
    setConfigDraft(configDraftFromTarget(selectedTarget, activeDataset, gpuOptions, triggerPhraseFromText(activeDataset?.name), defaultPreset));
    setConfigSnapshot(null);
    setConfigMessage("");
    setConfigError("");
    setConfigTriggerFollowsCaptions(true);
    setConfigPromptsFollowTrigger(true);
    // Dataset/target identities own hydration; background object refreshes must preserve edits.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [activeDataset?.id, selectedTarget?.id, trainingPresets]);

  // Declared after the reseed above so, in the commit that selects the run's target or dataset,
  // the resume choice lands on top of the freshly seeded draft rather than being wiped by it.
  useEffect(() => {
    const job = pendingIrisResume;
    if (!job || selectedTarget?.id !== savedRunTargetId(job)) return;
    const datasetId = savedRunDatasetId(job);
    if (datasetId && activeDataset?.id !== datasetId && datasets.some((dataset) => dataset.id === datasetId)) return;
    setPendingIrisResume(null);
    const adapter = savedRunAdapterDraft(job);
    setCustomizedConfigFields((current) => new Set([...current, "resumeFromJobId", ...Object.keys(adapter)]));
    setConfigDraft((current) => ({ ...current, ...adapter, resumeFromJobId: job.id, loadFromJobId: "" }));
    setConfigSnapshot(null);
  }, [pendingIrisResume, selectedTarget?.id, activeDataset?.id, datasets]);

  function canResumeIrisRun(job) {
    return trainingTargets.some((target) => target.id === savedRunTargetId(job));
  }

  function resumeIrisRunInNewTraining(job) {
    const targetId = savedRunTargetId(job);
    if (!canResumeIrisRun(job)) return;
    setIrisResumeSources((current) => [job, ...current.filter((saved) => saved.id !== job.id)]);
    setPendingIrisResume(job);
    setTrainingAction("new");
    setSelectedTargetId(targetId);
    const datasetId = savedRunDatasetId(job);
    if (datasetId && datasetId !== activeDataset?.id && datasets.some((dataset) => dataset.id === datasetId)) {
      openDatasetRef.current?.(datasetId);
    }
  }

  useEffect(() => {
    if (!configTriggerFollowsCaptions) {
      return;
    }
    const nextTriggerPhrase = triggerPhraseFromText(captionTriggerWords) || asText(selectedTarget?.defaults?.triggerWord);
    setConfigDraft((current) => {
      if ((current.triggerWord ?? "") === nextTriggerPhrase) {
        return current;
      }
      return { ...current, triggerWord: nextTriggerPhrase };
    });
    setConfigSnapshot(null);
    // Target identity is sufficient; catalog object refreshes must not invalidate the draft.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [captionTriggerWords, configTriggerFollowsCaptions, selectedTarget?.id]);

  // Keep the sample-prompts draft in sync with the trigger phrase until the user
  // edits the prompts (sc-8671). Once they type their own, configPromptsFollowTrigger
  // flips off and we leave their pool alone.
  useEffect(() => {
    if (!configPromptsFollowTrigger) {
      return;
    }
    setConfigDraft((current) => {
      const nextPrompts = promptListToLines(samplePromptsFromTrigger(current.triggerWord));
      if ((current.samplePrompts ?? "") === nextPrompts) {
        return current;
      }
      return { ...current, samplePrompts: nextPrompts };
    });
  }, [configDraft.triggerWord, configPromptsFollowTrigger]);

  useEffect(() => {
    setConfigDraft((current) => {
      if (!current.requestedGpu || gpuOptions.includes(current.requestedGpu)) {
        return current;
      }
      return { ...current, requestedGpu: gpuOptions[0] ?? "" };
    });
    setCaptionSettings((current) => {
      if (!current.requestedGpu || gpuOptions.includes(current.requestedGpu)) {
        return current;
      }
      return { ...current, requestedGpu: gpuOptions[0] ?? "" };
    });
    // The stable key captures the complete option set without array-identity churn.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [gpuOptionsKey]);

  // Live mirror of the unsaved-draft flag so imperative guards (the project-switch guard
  // registered with App, and the leave-guard callbacks) read the current value without
  // being re-created on every keystroke (sc-11970).
  const hasUnsavedDatasetDraftRef = useRef(hasUnsavedDatasetDraft);
  hasUnsavedDatasetDraftRef.current = hasUnsavedDatasetDraft;

  // Desktop-safe confirm before a transition would discard the current dataset draft
  // (sc-11970). Resolves true (proceed) when there's nothing unsaved or the user confirms.
  // Uses appConfirm (a real Modal) — window.confirm silently no-ops in the Tauri WebView.
  function confirmDiscardUnsavedDraft() {
    if (moveDatasetGuardRef.current) return Promise.resolve(false);
    if (!hasUnsavedDatasetDraftRef.current) {
      return Promise.resolve(true);
    }
    return appConfirm({
      title: "Discard unsaved changes?",
      message: "This dataset has unsaved changes. They will be lost if you continue.",
      confirmLabel: "Discard",
      cancelLabel: "Keep editing",
      tone: "danger",
    });
  }

  // Both dataset edits and customized run settings need an explicit discard before
  // the foreground page is released. Data Sets also owns its project-switch guard.
  usePageLeaveGuard(() => {
    if (datasetLibraryMode) return confirmDiscardUnsavedDraft();
    const queued = queuedTrainingRequestRef.current;
    const queuedRequestKey = queued && queued.projectId === activeProject?.id ? queued.requestKey : null;
    if (trainingRequestKey && trainingRequestKey === queuedRequestKey) return true;
    const defaultPreset = defaultPresetForTarget(trainingPresets, selectedTarget?.id);
    if (!customizedConfigFields.size && (!selectedTargetId || selectedTargetId === firstTarget?.id) &&
        (!selectedPresetId || selectedPresetId === defaultPreset?.id)) return true;
    return appConfirm({ title: "Leave Training Studio?",
      message: "Your customized training configuration will be discarded.",
      confirmLabel: "Discard", cancelLabel: "Keep editing", tone: "danger" });
  });

  useEffect(() => {
    if (!datasetLibraryMode || typeof registerProjectSwitchGuard !== "function") {
      return undefined;
    }
    // confirmDiscardUnsavedDraft reads a ref, so the registration itself is stable.
    return registerProjectSwitchGuard(() => confirmDiscardUnsavedDraft());
  }, [datasetLibraryMode, registerProjectSwitchGuard]);

  async function openDataset(
    datasetId,
    { preserveCurrentDraft = false, expectedDraftRevision, canCommit, onCommit } = {},
  ) {
    // Opening a DIFFERENT dataset re-seeds the whole editor; confirm before discarding an
    // unsaved draft (sc-11970). Re-opening the SAME dataset (internal reloads after a save)
    // never prompts — the ids match and the draft is already persisted. A declined request
    // must not take load ownership: an already-pending reload still owns busyDatasetId and
    // must be able to clear it when it settles.
    if (datasetId && datasetId !== activeDataset?.id) {
      const proceed = await confirmDiscardUnsavedDraft();
      if (!proceed) {
        return;
      }
    }
    const loadGeneration = ++datasetLoadGenerationRef.current;
    if (!datasetId) {
      setActiveDataset(null);
      setDraftName("");
      setSelectedAssetIds([]);
      setAssociatedCharacterId("");
      setSelectedDatasetId("");
      return;
    }
    setBusyDatasetId(datasetId);
    setDatasetError("");
    setDatasetMessage("");
    try {
      const draftRevision = expectedDraftRevision ?? datasetDraftRevisionRef.current;
      const dataset = await loadDataset(datasetId);
      // A refresh has already checked its first await. Check again at the actual
      // state commit: a rename, membership/caption edit, or a different open while
      // this load was pending must win over stale fetched data.
      if (
        loadGeneration !== datasetLoadGenerationRef.current ||
        (canCommit && !canCommit()) ||
        (preserveCurrentDraft && (
          activeDatasetIdRef.current !== datasetId ||
          dirtyRef.current ||
          datasetDraftRevisionRef.current !== draftRevision
        ))
      ) {
        return null;
      }
      onCommit?.();
      setActiveDataset(dataset);
      setDraftName(dataset?.name ?? "");
      setSelectedAssetIds(normalizeDatasetAssetIds(dataset, assets));
      setAssociatedCharacterId(dataset?.characterId ?? "");
      setSelectedDatasetId(dataset?.id ?? datasetId);
      return dataset;
    } catch (err) {
      setDatasetError(err.message);
      return null;
    } finally {
      if (loadGeneration === datasetLoadGenerationRef.current) setBusyDatasetId("");
    }
  }
  openDatasetRef.current = openDataset;

  async function onRefreshDatasets() {
    const refreshDatasetId = activeDatasetIdRef.current;
    await refreshTrainingDatasets(activeProject?.id);
    if (
      !refreshDatasetId ||
      activeDatasetIdRef.current !== refreshDatasetId ||
      dirtyRef.current
    ) {
      return;
    }
    await openDataset(refreshDatasetId, { preserveCurrentDraft: true });
  }

  async function handleMoveDataset(destinationProjectId) {
    if (!activeDataset || dirty || savingDataset || deletingDataset || moveDatasetGuardRef.current || !moveTrainingDataset) return;
    const dataset = activeDataset;
    const projectId = activeProject?.id;
    const destination = destinationWorkspaces.find((project) => project.id === destinationProjectId);
    if (!destination) return;
    const generation = datasetLoadGenerationRef.current;
    moveDatasetGuardRef.current = true;
    try {
      const proceed = await appConfirm({
        title: "Move dataset to another workspace?",
        message: `Move “${dataset.name}” to “${destination.name}”? Its images, captions, and analysis data will move with it. Its character association will be cleared.`,
        confirmLabel: "Move dataset", cancelLabel: "Cancel",
      });
      if (!proceed || generation !== datasetLoadGenerationRef.current || activeDatasetIdRef.current !== dataset.id || dirtyRef.current) return;
      setMovingDataset(true);
      setDatasetError("");
      await moveTrainingDataset(dataset.id, destinationProjectId, dataset.version, projectId);
      if (generation !== datasetLoadGenerationRef.current || activeDatasetIdRef.current !== dataset.id) return;
      clearDatasetDraft();
      setDatasetMessage(`Dataset moved to ${destination.name}`);
    } catch (error) {
      if (generation === datasetLoadGenerationRef.current) setDatasetError(error.message);
      // The Move dialog shows the failure of the move it started (see DatasetMoveDialog).
      return error.message;
    } finally {
      moveDatasetGuardRef.current = false;
      setMovingDataset(false);
    }
  }

  // Permanently delete the OPEN dataset — the backend wipes its on-disk root (images,
  // caption sidecars, embedding/face sidecars, manifest) and the SQLite index row. A
  // danger confirm gates it (window.confirm no-ops in the Tauri WebView); if any caption/
  // analysis/upscale/training job is still running against this dataset, the confirm warns
  // that yanking the files will fail those jobs. On success the editor is cleared like the
  // open-nothing branch of openDataset, and the hook's refresh drops it from the picker.
  async function handleDeleteDataset() {
    const dataset = activeDataset;
    if (!dataset?.id || moveDatasetGuardRef.current || deleteDatasetGuardRef.current || typeof deleteTrainingDataset !== "function") {
      return;
    }
    const itemCount = (dataset.items ?? []).length;
    const runningJobs = jobs.filter(
      (job) => job.payload?.datasetId === dataset.id && !terminalStatuses.has(job.status),
    ).length;
    const jobWarning = runningJobs
      ? ` ${runningJobs} running job${runningJobs === 1 ? "" : "s"} on this dataset will fail once its files are removed.`
      : "";
    const proceed = await appConfirm({
      title: "Delete this dataset?",
      message: `“${dataset.name}” and all ${itemCount} image${itemCount === 1 ? "" : "s"}, their captions, and analysis data will be permanently deleted. This cannot be undone.${jobWarning}`,
      confirmLabel: "Delete permanently",
      cancelLabel: "Cancel",
      tone: "danger",
    });
    if (!proceed) {
      return;
    }
    deleteDatasetGuardRef.current = true;
    setDeletingDataset(true);
    setDatasetError("");
    setDatasetMessage("");
    try {
      await deleteTrainingDataset(dataset.id, activeProject?.id);
      setActiveDataset(null);
      setDraftName("");
      setSelectedAssetIds([]);
      setAssociatedCharacterId("");
      setSelectedDatasetId("");
      setDatasetMessage("Dataset deleted");
    } catch (err) {
      setDatasetError(err.message);
    } finally {
      setDeletingDataset(false);
      deleteDatasetGuardRef.current = false;
    }
  }

  useEffect(() => {
    if (
      !datasetLibraryMode ||
      !completedDatasetJobId ||
      !activeDataset?.id ||
      dirty ||
      handledDatasetJobsRef.current.has(completedDatasetJobId)
    ) {
      return undefined;
    }
    const jobId = completedDatasetJobId;
    const datasetId = activeDataset.id;
    const draftRevision = datasetDraftRevisionRef.current;
    const handledJobs = handledDatasetJobsRef.current;
    handledJobs.add(jobId);
    let canceled = false;
    let settled = false;
    const canCommit = () => (
      !canceled &&
      activeDatasetIdRef.current === datasetId &&
      datasetDraftRevisionRef.current === draftRevision
    );
    void (async () => {
      try {
        await refreshTrainingDatasets(activeProject?.id);
        if (!canCommit()) return;
        const dataset = await openDatasetRef.current?.(datasetId, {
          preserveCurrentDraft: true,
          expectedDraftRevision: draftRevision,
          canCommit,
          // Hydration can briefly make the editor dirty before the draft-seeding effect.
          // Mark the refresh handled before those state updates trigger cleanup.
          onCommit: () => { settled = true; },
        });
        if (canceled || !dataset) return;
        const count = completedDatasetJobCount;
        setDatasetMessage(
          completedDatasetJobType === "training_caption"
            ? Number.isFinite(count)
              ? `Captioning completed for ${count} image${count === 1 ? "" : "s"}.`
              : "Captioning completed."
            : Number.isFinite(count)
              ? `Parquet import completed with ${count} image${count === 1 ? "" : "s"}.`
              : "Parquet import completed.",
        );
        setDatasetError("");
        settled = true;
      } catch (err) {
        if (!canceled) {
          handledJobs.delete(jobId);
          const label = completedDatasetJobType === "training_caption" ? "Captioning" : "Parquet import";
          setDatasetError(`${label} completed, but the dataset could not be reloaded: ${err.message}`);
        }
      }
    })();
    return () => {
      canceled = true;
      if (!settled) {
        handledJobs.delete(jobId);
      }
    };
  }, [activeDataset?.id, activeDatasetIdRef, activeProject?.id, completedDatasetJobCount, completedDatasetJobId,
  completedDatasetJobType, datasetDraftRevisionRef, datasetLibraryMode, dirty, refreshTrainingDatasets,
  setDatasetError, setDatasetMessage]);

  // sc-24815 — offer to attach a finished run's adapter back to the character that owns
  // the dataset it trained from. Single-fire is the entire safety story: `attach_lora`
  // mints a fresh character_lora_<hex> id and prepends it per call
  // (crates/sceneworks-core/src/character_store.rs:644), so a second attach is a
  // duplicate rather than an upsert. Four separate things can re-present the same
  // completed job — a re-render, a reload, a project switch, and the fact that BOTH
  // Training panes stay mounted under keep-alive — so every check below reads the
  // per-project answer FRESH (storage ∪ this window's Map) instead of depending on state
  // that a sibling effect could still be stale about. Only the training-mode instance
  // ever asks: the Data Sets pane renders this same component with `datasetLibraryMode`
  // set, and two askers would mean two attaches.
  useEffect(() => {
    // A project switch drops any unanswered offer: the attach acts on the ACTIVE
    // project, so a carried-over question could name a character the new project does
    // not have. Nothing is cached here — the offer effect re-reads decisions per project.
    setTrainedLoraOffer(null);
    setTrainedLoraOfferError(null);
  }, [activeProject?.id]);

  useEffect(() => {
    if (datasetLibraryMode || typeof attachCharacterLora !== "function") {
      return;
    }
    const projectId = activeProject?.id;
    const decided = mergeTrainedLoraOfferDecisions(
      projectId,
      trainedLoraDecisionsRef.current.get(projectId),
    );
    const candidate = trainedLoraOfferCandidate({
      jobs,
      datasets,
      characters,
      loras,
      projectId,
      decidedJobIds: decided,
    });
    // Keep an unanswered question on screen (a second run finishing must not replace
    // it), but replace one that belongs to a project the user has left OR that has since
    // been answered — here, across a project round trip, or in another window.
    setTrainedLoraOffer((current) => {
      if (current && (current.projectId !== projectId || decided.has(current.jobId))) {
        return candidate;
      }
      return current ?? candidate;
    });
  }, [
    activeProject?.id,
    attachCharacterLora,
    characters,
    datasetLibraryMode,
    datasets,
    jobs,
    loras,
    trainedLoraDecisionRevision,
  ]);

  // A second window answering the same run must retire the offer in this one too, or
  // each accept prepends its own link row. Re-running the offer effect does the
  // retiring (it re-reads storage and replaces an answered offer with the next
  // candidate) — nulling the offer here would leave that next run unoffered.
  useEffect(() => {
    const projectId = activeProject?.id;
    if (datasetLibraryMode || !projectId || typeof window === "undefined") {
      return undefined;
    }
    const key = trainedLoraDecisionsKey(projectId);
    function retireIfAnswered(event) {
      if (event?.key && event.key !== key) {
        return;
      }
      setTrainedLoraDecisionRevision((revision) => revision + 1);
    }
    window.addEventListener("storage", retireIfAnswered);
    return () => window.removeEventListener("storage", retireIfAnswered);
  }, [activeProject?.id, datasetLibraryMode]);

  // Records the answer in BOTH places before the offer disappears, so neither a
  // re-render, a project round trip, nor a reload can present the same job id again —
  // including when the storage write itself is what failed.
  function decideTrainedLoraOffer(projectId, jobId) {
    if (!projectId || !jobId) {
      return;
    }
    const session = trainedLoraDecisionsRef.current.get(projectId) ?? new Set();
    session.add(jobId);
    trainedLoraDecisionsRef.current.set(projectId, session);
    rememberTrainedLoraOfferDecision(projectId, jobId);
    setTrainedLoraOffer((current) => (current?.jobId === jobId ? null : current));
    setTrainedLoraOfferError(null);
    setTrainedLoraDecisionRevision((revision) => revision + 1);
  }

  async function acceptTrainedLoraOffer() {
    // A ref, not the state flag: the cost of a second call is a duplicate link row, and a
    // ref cannot be raced by another click that lands before React commits the state.
    if (!trainedLoraOffer || attachingTrainedLoraRef.current) {
      return;
    }
    const offer = trainedLoraOffer;
    attachingTrainedLoraRef.current = true;
    setAttachingTrainedLora(true);
    setTrainedLoraOfferError(null);
    // `attachCharacterLora` reports failure through the shared error channel and
    // resolves to null instead of throwing (useCharacters' withCharacterApi), so the
    // returned character is the only success signal. Anything else keeps the offer up
    // for a retry and records nothing — an adapter that never attached must not be
    // written off as answered.
    const updated = await attachCharacterLora(offer.characterId, offer.payload).catch(() => null);
    attachingTrainedLoraRef.current = false;
    setAttachingTrainedLora(false);
    if (!updated) {
      setTrainedLoraOfferError({
        jobId: offer.jobId,
        message: `Could not attach ${offer.loraName}. Try again, or attach it later from Character Studio.`,
      });
      return;
    }
    setConfigMessage(`Attached ${offer.loraName} to ${offer.characterName} — see its LoRAs panel in Character Studio.`);
    decideTrainedLoraOffer(offer.projectId, offer.jobId);
  }

  function declineTrainedLoraOffer() {
    if (!trainedLoraOffer || attachingTrainedLoraRef.current) {
      return;
    }
    decideTrainedLoraOffer(trainedLoraOffer.projectId, trainedLoraOffer.jobId);
  }

  // Starting a new dataset abandons the current draft — confirm before discarding unsaved
  // work (sc-11970), then clear to a blank draft.
  async function startNewDataset() {
    const proceed = await confirmDiscardUnsavedDraft();
    if (!proceed) {
      return;
    }
    clearDatasetDraft();
  }

  // Append picked references to an item, never past the reference cap — the picker cannot hand
  // the item more than the model accepts, and the user is told how many did not fit.
  function addItemReferences(selectionId, pickedIds) {
    const { next, dropped } = appendReferences(referenceDraftById[selectionId] ?? [], pickedIds, {
      cap: datasetReferenceLimit,
      itemId: selectionId,
    });
    const current = referenceDraftById[selectionId] ?? [];
    const rejectedIds = [...new Set(pickedIds)].filter((id) => id && id !== selectionId && !next.includes(id));
    const accepted = next.length - current.length;
    setItemReferences(selectionId, next);
    if (dropped > 0) {
      setDatasetError(`Attached ${accepted} of ${accepted + dropped} references. Maximum ${datasetReferenceLimit} reference${datasetReferenceLimit === 1 ? "" : "s"}; ${dropped} not added.`);
    } else {
      setDatasetError("");
    }
    return { accepted, dropped, rejectedIds };
  }

  // Upload dropped files as dataset-only images, then attach them as references (sc-24161) —
  // the same upload path dataset items use, so they re-save by project path like those do.
  async function importItemReferences(selectionId, fileList) {
    const files = Array.from(fileList ?? []).filter(isImageUpload);
    if (!files.length) {
      return;
    }
    importController.current?.abort();
    const controller = new AbortController();
    importController.current = controller;
    const projectId = activeProject?.id;
    setImportingAssets(true);
    setImportProgress(`Uploading 0 of ${files.length}…`);
    setDatasetError("");
    const results = await uploadDatasetFiles(files, controller, projectId);
    if (controller.signal.aborted) return;
    const imported = results.filter((result) => result.value).map(({ value }) => ({ ...value, datasetOnly: true }));
    setUploadedDatasetAssets((current) => [...imported, ...current.filter((item) => !imported.some((asset) => item.id === asset.id))]);
    const { accepted, dropped, rejectedIds } = addItemReferences(selectionId, imported.map((asset) => asset.id));
    const failed = results.filter((result) => result.error);
    const capNote = dropped ? ` Maximum ${datasetReferenceLimit} reference${datasetReferenceLimit === 1 ? "" : "s"}; ${dropped} not added.` : "";
    const failureNote = failed.length ? ` Failed to upload: ${failed.map(({ file }) => file.name).join(", ")}. Retry those files.` : "";
    const message = `Attached ${accepted} of ${files.length} references.${capNote}${failureNote}`;
    setDatasetMessage(message);
    if (dropped || failed.length) setDatasetError(message);
    setImportingAssets(false);
    return { complete: failed.length === 0 && dropped === 0, rejectedIds };
  }

  function updateConfigDraft(field, value) {
    setConfigMessage("");
    setConfigError("");
    setConfigSnapshot(null);
    if (field === "triggerWord") {
      setConfigTriggerFollowsCaptions(false);
    }
    if (field === "samplePrompts") {
      setConfigPromptsFollowTrigger(false);
    }
    if (field === "optimizer" && customizedConfigFields.size === 0) {
      const matchingPreset = targetPresets.find((preset) => preset.optimizer === value);
      if (matchingPreset && matchingPreset.id !== selectedPreset?.id) {
        applyTrainingPreset(matchingPreset, { message: `${matchingPreset.name} applied` });
        return;
      }
    }
    setCustomizedConfigFields((current) => new Set([...current, field]));
    // sc-2124: a preset's bucket ladder follows the Resolution field (draftWithResolution).
    setConfigDraft((current) =>
      field === "resolution" ? draftWithResolution(current, selectedTarget, value) : { ...current, [field]: value },
    );
  }

  function applyTrainingPreset(preset, { message = "Preset applied" } = {}) {
    if (!selectedTarget || !preset) {
      return;
    }
    setSelectedPresetId(preset.id);
    setCustomizedConfigFields(new Set());
    setConfigDraft((current) =>
      configDraftFromTarget(
        selectedTarget,
        activeDataset,
        gpuOptions,
        current.triggerWord || triggerPhraseFromText(captionTriggerWords),
        preset,
        { outputName: current.outputName },
      ),
    );
    setConfigTriggerFollowsCaptions(false);
    // Presets don't carry sample prompts today, so keep prompts tracking the
    // (now-frozen) trigger phrase rather than leaving a stale custom pool.
    setConfigPromptsFollowTrigger(true);
    setConfigSnapshot(null);
    setConfigMessage(message);
    setConfigError("");
  }

  function updateSelectedPreset(presetId) {
    const preset = targetPresets.find((item) => item.id === presetId);
    if (preset) {
      applyTrainingPreset(preset);
    }
  }

  // Picking a quality tier swaps in the sibling preset that carries it, so every
  // hyperparameter moves with it. Unlike the optimizer path below, this applies even
  // when fields are customized: `advanced.qualityPreset` is inert provenance, so
  // writing it to the draft alone would leave the control a no-op (sc-10483).
  function updateQualityTier(tier) {
    const preset = presetForQualityTier(targetPresets, selectedPreset, tier);
    if (preset && preset.id !== selectedPreset?.id) {
      applyTrainingPreset(preset, { message: `${preset.name} applied` });
    }
  }

  function updateCaptionSetting(field, value) {
    setDatasetMessage("");
    setDatasetError("");
    setCaptionSettings((current) => ({ ...current, [field]: value }));
  }

  function toggleCaptionExtraOption(value) {
    setDatasetMessage("");
    setCaptionSettings((current) => {
      const values = current.extraOptions.includes(value)
        ? current.extraOptions.filter((option) => option !== value)
        : [...current.extraOptions, value];
      return { ...current, extraOptions: values };
    });
  }

  function resetConfigDefaults() {
    if (!selectedTarget) {
      return;
    }
    const defaultPreset = defaultPresetForTarget(trainingPresets, selectedTarget.id);
    setSelectedPresetId(defaultPreset?.id ?? "");
    setCustomizedConfigFields(new Set());
    setConfigDraft(configDraftFromTarget(selectedTarget, activeDataset, gpuOptions, triggerPhraseFromText(captionTriggerWords), defaultPreset));
    setConfigTriggerFollowsCaptions(true);
    setConfigPromptsFollowTrigger(true);
    setConfigSnapshot(null);
    setConfigMessage("Defaults restored");
    setConfigError("");
  }

  // Apply sequential names to the saved dataset's items server-side (sc-2025:
  // moved out of the per-item rows to a dataset-level action). Persists current
  // membership/captions first so the rename targets the live item set.
  async function applyOrderedNames() {
    if (!activeDataset?.id || renaming) {
      return;
    }
    setRenaming(true);
    setDatasetError("");
    setDatasetMessage("");
    try {
      const saved = await persistDataset();
      if (!saved?.id) {
        return;
      }
      const items = (saved.items ?? []).map((item, index) => {
        const nextName = orderedName(index, renamePrefix || saved.name);
        const extension = String(item.path ?? "").split(".").pop() || "png";
        return {
          itemId: item.id,
          newItemId: nextName,
          fileStem: nextName,
          displayName: `${nextName}.${extension}`,
        };
      });
      const next = await batchRenameDataset(saved.id, { items });
      if (next) {
        setActiveDataset(next);
        setSelectedAssetIds(normalizeDatasetAssetIds(next, assets));
        setSelectedDatasetId(next.id);
        setDatasetMessage("Ordered names applied");
      }
    } catch (err) {
      setDatasetError(err.message);
    } finally {
      setRenaming(false);
    }
  }

  function addAssets(ids, characterId = null) {
    const additions = (ids ?? []).filter(Boolean);
    if (!additions.length) {
      return;
    }
    setDatasetMessage("");
    setSelectedAssetIds((current) => Array.from(new Set([...current, ...additions])));
    // sc-2022: importing a character's images associates the dataset with it.
    if (characterId) {
      setAssociatedCharacterId(characterId);
    }
  }

  // Accepts a FileList from either the dialog's file input or a drag/drop, so
  // both entry points share the import + caption-pairing path.
  async function handleImport(fileList) {
    const files = Array.from(fileList ?? []);
    if (!files.length) {
      return;
    }
    importController.current?.abort();
    const controller = new AbortController();
    importController.current = controller;
    const projectId = activeProject?.id;
    setImportingAssets(true);
    setImportProgress(`Uploading 0 of ${files.length}…`);
    setDatasetError("");
    setDatasetMessage("");
    try {
      const imageFiles = files.filter(isImageUpload);
      const captionFiles = files.filter(
        (file) => !isImageUpload(file) && (isCaptionUpload(file) || isJsonCaptionSidecar(file)),
      );

      // Pair each caption with an image by filename stem (`Mira_01.txt` → `Mira_01.png`). A
      // `<stem>.json` sidecar (sc-25685) carries named caption fields, and its `caption`/`text`
      // fills the caption when the stem has no `.txt`.
      const sidecarEntries = [];
      for (const file of captionFiles) {
        const jsonByTypeOnly = isJsonCaptionSidecar(file) && uploadFileExtension(file.name) !== "json";
        sidecarEntries.push({ name: jsonByTypeOnly ? `${file.name}.json` : file.name, text: await file.text() });
      }
      const { byStem: sidecarByStem, ignored: ignoredSidecars } = collectCaptionSidecars(sidecarEntries);

      const imported = [];
      const captionsByAssetId = {};
      const namedCaptionsByAssetId = {};
      const results = await uploadDatasetFiles(imageFiles, controller, projectId);
      if (controller.signal.aborted) return;
      const failures = results.filter((result) => result.error);
      for (const { file, value: asset } of results) {
        if (!asset) continue;
        const datasetAsset = { ...asset, datasetOnly: true };
        imported.push(datasetAsset.id);
        setUploadedDatasetAssets((current) => [datasetAsset, ...current.filter (item => item.id !== datasetAsset.id)]);
        const sidecar = sidecarByStem.get(uploadFileStem(file.name));
        if (sidecar?.text) captionsByAssetId[asset.id] = { source: "imported", text: sidecar.text };
        if (sidecar?.captions && Object.keys(sidecar.captions).length) namedCaptionsByAssetId[asset.id] = sidecar.captions;
      }
      if (failures.length) setDatasetError(`Failed to upload: ${failures.map(({ file }) => file.name).join(", ")}. Retry those files.`);

      if (imported.length) {
        setSelectedAssetIds((current) => Array.from(new Set([...current, ...imported])));
        if (Object.keys(captionsByAssetId).length) {
          setCaptionDraftById((current) => ({ ...current, ...captionsByAssetId }));
        }
        if (Object.keys(namedCaptionsByAssetId).length) {
          setNamedCaptionsById((current) => ({ ...current, ...namedCaptionsByAssetId }));
        }
        const imageStems = new Set(imageFiles.map((file) => uploadFileStem(file.name)));
        const ignoredNames = new Set(ignoredSidecars);
        const unmatchedCaptions = captionFiles.filter(
          (file) => !imageStems.has(uploadFileStem(file.name)) && !ignoredNames.has(uploadFileBaseName(file.name)),
        ).length;
        const matchedCaptions = Object.keys(captionsByAssetId).length;
        const matchedNamed = Object.keys(namedCaptionsByAssetId).length;
        const captionNote = matchedCaptions ? ` with ${matchedCaptions} caption${matchedCaptions === 1 ? "" : "s"}` : "";
        const namedNote = matchedNamed
          ? ` ${matchedNamed} image${matchedNamed === 1 ? "" : "s"} got named caption fields.`
          : "";
        const unmatchedNote = unmatchedCaptions
          ? ` ${unmatchedCaptions} caption file${unmatchedCaptions === 1 ? "" : "s"} had no matching image.`
          : "";
        const ignoredNote = ignoredSidecars.length
          ? ` Ignored ${ignoredSidecars.length} caption .json file${ignoredSidecars.length === 1 ? "" : "s"} that ${ignoredSidecars.length === 1 ? "is" : "are"} not an object of text fields: ${ignoredSidecars.join(", ")}.`
          : "";
        setDatasetMessage(
          `Imported ${imported.length} image${imported.length === 1 ? "" : "s"}${captionNote}. Save the dataset to keep them.${namedNote}${unmatchedNote}${ignoredNote}`,
        );
      } else {
        setDatasetError("No images were imported.");
      }
    } catch (err) {
      if (!controller.signal.aborted) setDatasetError(err.message);
    } finally {
      if (!controller.signal.aborted) setImportingAssets(false);
    }
  }

  // Persist membership + caption edits. Returns the saved dataset (or null) and
  // re-syncs local state from it. Shared by Save, Apply ordered names, and the
  // caption dialog so captioning/rename always act on the live persisted items.
  async function persistDataset(selectionOverride, baseOverride) {
    // `baseOverride` lets a follow-up save (e.g. dedupe's second persist) act on a just-saved dataset
    // whose React state hasn't flushed yet — without it, `activeDataset`/`assetsById` are stale and a
    // re-materialized item key can miss `assetsById`, silently dropping kept images. Rebuild the
    // item and reference asset maps from the override so every kept item and ordered reference
    // resolves under the server-assigned keys returned by the first save.
    const base = baseOverride ?? activeDataset;
    const baseAssetsById = baseOverride
      ? new Map([
          ...assetsById,
          ...datasetOwnedAssets(baseOverride, activeProject?.id, assets).map((asset) => [
            asset.id,
            asset,
          ]),
          ...datasetReferenceAssets(baseOverride, activeProject?.id, assets).map((asset) => [
            asset.id,
            asset,
          ]),
        ])
      : assetsById;
    const baseReferenceDraftById = baseOverride
      ? referenceDraftsFromDataset(baseOverride)
      : referenceDraftById;
    const payload = datasetPayload({
      activeDataset: base,
      assetsById: baseAssetsById,
      associatedCharacterId,
      captionDraftById,
      namedCaptionsById,
      holdoutById,
      referenceDraftById: baseReferenceDraftById,
      name: draftName,
      selectedAssetIds: selectionOverride ?? selectedAssetIds,
    });
    // Caption jobs can finish while this editor holds an older snapshot (or a dirty draft
    // that cannot be auto-refreshed). Never re-save its unedited captions over those results.
    const dataset = base
      ? await updateDataset(base.id, preserveUneditedDatasetCaptions(payload, activeDataset ?? base))
      : await createDataset(payload);
    if (dataset) {
      if (!base) setSavedDraft(dataset);
      setActiveDataset(dataset);
      setDraftName(dataset.name ?? draftName.trim());
      setUploadedDatasetAssets([]);
      setNamedCaptionsById({});
      setHoldoutById({});
      setSelectedAssetIds(normalizeDatasetAssetIds(dataset, assets));
      setAssociatedCharacterId(dataset.characterId ?? "");
      setSelectedDatasetId(dataset.id ?? "");
    }
    return dataset;
  }

  async function saveDataset() {
    if (!canSave || moveDatasetGuardRef.current) {
      return;
    }
    setSavingDataset(true);
    setDatasetError("");
    setDatasetMessage("");
    try {
      const existing = Boolean(activeDataset);
      const dataset = await persistDataset();
      if (dataset) {
        setDatasetMessage(existing ? "Dataset changes saved" : "Dataset created");
      }
    } catch (err) {
      setDatasetError(err.message);
    } finally {
      setSavingDataset(false);
    }
  }

  async function uploadPreparedBundle(member, file) {
    const itemId = resolveSavedItemId(activeDataset, member);
    if (!activeDataset?.id || !itemId || typeof uploadLtxPreparedBundle !== "function") {
      throw new Error("Save this dataset item before uploading its prepared bundle.");
    }
    const owner = committedSidecarContext.current?.owner;
    setDatasetError("");
    setDatasetMessage("");
    try {
      const dataset = await uploadLtxPreparedBundle(activeDataset.id, itemId, file);
      if (applyItemExtrasAnswer(owner, dataset, itemId)) {
        setDatasetMessage(`Prepared LTX bundle attached to ${assetDisplayName(member)}.`);
      }
      return dataset;
    } catch (error) {
      if (isActiveDatasetOwner(owner)) setDatasetError(error.message);
      throw error;
    }
  }

  // SW-7468: detach one saved item's LTX prepared bundle; the API answers with the updated dataset.
  async function removePreparedBundle(member) {
    const itemId = resolveSavedItemId(activeDataset, member);
    if (!activeDataset?.id || !itemId || typeof removeLtxPreparedBundle !== "function") {
      throw new Error("Save this dataset item before removing its prepared bundle.");
    }
    const owner = committedSidecarContext.current?.owner;
    setDatasetError("");
    setDatasetMessage("");
    try {
      const dataset = await removeLtxPreparedBundle(activeDataset.id, itemId);
      if (applyItemExtrasAnswer(owner, dataset, itemId)) {
        setDatasetMessage(`Prepared LTX bundle removed from ${assetDisplayName(member)}.`);
      }
      return dataset;
    } catch (error) {
      if (isActiveDatasetOwner(owner)) setDatasetError(error.message);
      throw error;
    }
  }

  // Iris depth / restoration sidecars (sc-25687 / sc-25688): attach (file) or remove (null) one
  // saved item's depth map / mask / degraded input; the API answers with the updated dataset.
  const sidecarOwner = useMemo(() => ({ projectId: activeProject?.id, datasetId: activeDataset?.id, token }),
    [activeProject?.id, activeDataset?.id, token]);
  const committedSidecarContext = useRef(null);
  useInsertionEffect(() => {
    committedSidecarContext.current = { owner: sidecarOwner };
    return () => { committedSidecarContext.current = null; };
  }, [sidecarOwner]);
  // An immediate per-item extras answer (LTX bundle, Iris sidecar) applies only while the dataset it
  // was sent for is still the one open, and then only that item's extras and the dataset version
  // change (SW-7468): unsaved captions, added/removed images and references stay as they are.
  const isActiveDatasetOwner = useCallback((owner) => {
    const current = committedSidecarContext.current?.owner;
    return Boolean(owner && current && current.projectId === owner.projectId && current.datasetId === owner.datasetId);
  }, []);
  const applyItemExtrasAnswer = useCallback((owner, dataset, itemId) => {
    if (!isActiveDatasetOwner(owner)) return false;
    setActiveDataset((current) => mergeDatasetItemExtras(current, dataset, itemId));
    return true;
  }, [isActiveDatasetOwner, setActiveDataset]);
  const irisSidecar = useCallback(async (item, kind, file, fields) => {
    if (committedSidecarContext.current?.owner !== sidecarOwner) throw new Error("Dataset changed.");
    const dataset = await irisItemSidecar(
      { projectId: sidecarOwner.projectId, datasetId: sidecarOwner.datasetId, itemId: item.id, kind, file, fields },
      { token: sidecarOwner.token },
    );
    applyItemExtrasAnswer(sidecarOwner, dataset, item.id);
    return dataset;
  }, [sidecarOwner, applyItemExtrasAnswer]);

  async function importParquetDataset(settings) {
    setDatasetError("");
    setDatasetMessage("");
    try {
      if (!draftName.trim()) {
        throw new Error("Name the dataset before importing Parquet metadata.");
      }
      if (memberAssets.length) {
        throw new Error("Parquet import currently requires an empty dataset.");
      }
      // A new draft has no server id yet. Persist the named empty destination as part
      // of the import action so users do not need a placeholder image or a separate save.
      const saved = await persistDataset([], activeDataset ?? undefined);
      if (!saved?.id) {
        throw new Error("The empty dataset could not be created.");
      }
      const job = await createTrainingDatasetParquetImportJob(saved.id, settings);
      setDatasetMessage(
        `Parquet import queued${job?.id ? ` (${job.id})` : ""}. Track it in the Queue, then refresh this dataset when it finishes.`,
      );
      return job;
    } catch (err) {
      setDatasetError(errorMessage(err, "Could not start the Parquet import."));
      throw err;
    }
  }

  // Queue a Joy Caption job for the dialog's scope: a single image (Re-Caption)
  // or every item ("Caption all" / "Re-caption all"). Saves first so the job
  // sees the live items, then targets them via the itemIds filter.
  async function runCaptionJob() {
    if (!captionDialog || captioning) {
      return;
    }
    setCaptioning(true);
    setDatasetError("");
    setDatasetMessage("");
    try {
      const saved = await persistDataset();
      if (!saved?.id) {
        setDatasetError("Save the dataset before captioning.");
        return;
      }
      let itemIds;
      if (captionDialog.type === "item") {
        const id = resolveSavedItemId(saved, captionDialog.member);
        if (!id) {
          setDatasetError("Could not resolve that image to re-caption.");
          return;
        }
        itemIds = [id];
      } else if (captionDialog.type === "flagged") {
        // sc-6537: re-caption the caption-alignment-flagged items. Filter to IDs still present in the
        // just-saved dataset so a stale readout can't target removed items.
        const flagged = new Set(captionDialog.itemIds ?? []);
        itemIds = (saved.items ?? []).map((item) => item.id).filter((id) => flagged.has(id));
        if (!itemIds.length) {
          setDatasetError("No mismatched images to re-caption.");
          return;
        }
      }
      const payload = {
        ...trainingCaptionJobPayload({
          ...captionSettings, variant: loopUtilityTier(loopCaptionModel, captionSettings.variant),
        }),
        ...(itemIds ? { itemIds, recaption: true } : {}),
      };
      const job = await createCaptionJob(saved.id, payload);
      setDatasetMessage(`Caption job queued${job?.id ? ` (${job.id})` : ""}. Track it in the Queue.`);
      setCaptionDialog(null);
    } catch (err) {
      setDatasetError(err.message);
    } finally {
      setCaptioning(false);
    }
  }

  // One-tap "drop duplicates" (sc-6539): remove the exact/near-duplicate copies the readiness report
  // chose (keeping the sharpest of each), then re-persist. Saves first so the plan's item ids line up
  // with the live dataset, then maps them to selection keys and drops them. Non-destructive: the
  // originals stay in the library/uploads and can be re-added.
  async function removeDuplicates(removeIds) {
    return removeDatasetImages(removeIds, true);
  }

  // Manual Doctor selections use the same persistence path, without claiming that the chosen
  // images are exact copies or that the sharpest was automatically kept.
  async function removeDatasetImages(removeIds, automaticDuplicates = false) {
    if (!removeIds?.length || savingDataset) {
      return false;
    }
    setSavingDataset(true);
    setDatasetError("");
    setDatasetMessage("");
    try {
      const saved = await persistDataset();
      if (!saved?.id) {
        setDatasetError("Save the dataset before deleting images.");
        return false;
      }
      const { nextSelection, removedCount } = selectionAfterDuplicateRemoval({
        dataset: saved,
        currentSelection: normalizeDatasetAssetIds(saved, assets),
        removeIds,
      });
      if (!removedCount) {
        setDatasetError("Those images are no longer in the dataset.");
        return false;
      }
      const updated = await persistDataset(nextSelection, saved);
      if (updated) {
        setDatasetMessage(
          automaticDuplicates
            ? `Removed ${removedCount} duplicate${removedCount === 1 ? "" : "s"}, keeping the sharpest of each. The originals stay in your library.`
            : `Deleted ${removedCount} image${removedCount === 1 ? "" : "s"} from the dataset. Library originals are kept.`,
        );
      }
      return Boolean(updated);
    } catch (err) {
      setDatasetError(err.message);
      return false;
    } finally {
      setSavingDataset(false);
    }
  }

  // One-tap "upscale low-res" (sc-6539): enqueue a Real-ESRGAN job over the resolution-flagged items.
  // Saves first so the job sees the live items, then targets only those still present. The worker
  // re-points each item at the upscaled bytes on completion, so the dataset refreshes asynchronously.
  async function upscaleLowRes(itemIds) {
    if (!itemIds?.length || savingDataset) {
      return;
    }
    setSavingDataset(true);
    setDatasetError("");
    setDatasetMessage("");
    try {
      const saved = await persistDataset();
      if (!saved?.id) {
        setDatasetError("Save the dataset before upscaling.");
        return;
      }
      const present = new Set((saved.items ?? []).map((item) => item.id));
      const targets = itemIds.filter((id) => present.has(id));
      if (!targets.length) {
        setDatasetError("No low-resolution images to upscale.");
        return;
      }
      const job = await createTrainingDatasetUpscaleJob(saved.id, { itemIds: targets });
      setDatasetMessage(
        `Upscale job queued${job?.id ? ` (${job.id})` : ""}. Track it in the Queue; the dataset updates when it finishes.`,
      );
    } catch (err) {
      setDatasetError(err.message);
    } finally {
      setSavingDataset(false);
    }
  }

  // CLIP analysis (sc-6535): enqueue the embedding pass over the whole dataset, producing the
  // embedding sidecar the readiness fold reads (Variety / aesthetic / off-style outliers / caption
  // alignment). Saves first so the job sees the live items; async (GPU), readiness updates on finish.
  async function analyzeDataset() {
    if (savingDataset) {
      return;
    }
    setSavingDataset(true);
    setDatasetError("");
    setDatasetMessage("");
    try {
      const saved = await persistDataset();
      if (!saved?.id) {
        setDatasetError("Save the dataset before analyzing.");
        return;
      }
      const job = await createTrainingDatasetAnalysisJob(saved.id, {});
      setDatasetMessage(
        `Analysis queued${job?.id ? ` (${job.id})` : ""}. Track it in the Queue; the readiness updates when it finishes.`,
      );
    } catch (err) {
      setDatasetError(err.message);
    } finally {
      setSavingDataset(false);
    }
  }

  // Person face check (sc-6538): enqueue the SCRFD+ArcFace pass over the whole dataset, producing the
  // face sidecar the readiness fold reads (identity / no-face / small-subject). Saves first so the job
  // sees the live items; async (GPU), so the readiness updates when it finishes, like the CLIP pass.
  async function analyzeFaces() {
    if (savingDataset) {
      return;
    }
    setSavingDataset(true);
    setDatasetError("");
    setDatasetMessage("");
    try {
      const saved = await persistDataset();
      if (!saved?.id) {
        setDatasetError("Save the dataset before checking faces.");
        return;
      }
      const job = await createTrainingDatasetFaceAnalysisJob(saved.id, {});
      setDatasetMessage(
        `Face check queued${job?.id ? ` (${job.id})` : ""}. Track it in the Queue; the readiness updates when it finishes.`,
      );
    } catch (err) {
      setDatasetError(err.message);
    } finally {
      setSavingDataset(false);
    }
  }

  // Subject masks (sc-2126): enqueue SAM3 person segmentation over the whole dataset. Saves first so
  // the job sees the live items; async (GPU), the mask report refreshes when the job completes.
  async function generateSubjectMasks() {
    if (savingDataset) {
      return;
    }
    setSavingDataset(true);
    setDatasetError("");
    setDatasetMessage("");
    try {
      const saved = await persistDataset();
      if (!saved?.id) {
        setDatasetError("Save the dataset before generating subject masks.");
        return;
      }
      const job = await createTrainingDatasetSubjectMaskJob(saved.id, {});
      setDatasetMessage(
        `Subject mask job queued${job?.id ? ` (${job.id})` : ""}. Track it in the Queue; the masks appear when it finishes.`,
      );
    } catch (err) {
      setDatasetError(err.message);
    } finally {
      setSavingDataset(false);
    }
  }

  // Replace one image's subject mask with an uploaded file (sc-2126). The file is checked against the
  // same limits the API enforces first; a server field error is rethrown for the card to show.
  async function uploadSubjectMask(member, file) {
    const fileError = subjectMaskFileError(file);
    if (fileError) {
      throw new Error(fileError);
    }
    const itemId = resolveSavedItemId(activeDataset, member);
    if (!activeDataset?.id || !itemId || typeof uploadTrainingDatasetSubjectMask !== "function") {
      throw new Error("Save this dataset item before uploading its subject mask.");
    }
    const report = await uploadTrainingDatasetSubjectMask(activeDataset.id, itemId, file);
    // The upload answers with the updated report — authoritative, so no refetch.
    setSubjectMasks(report ?? null);
    setDatasetMessage(`Subject mask replaced for ${assetDisplayName(member)}.`);
    return report;
  }

  // SW-7468: remove one image's subject mask (generated or uploaded). Like an upload, the API answers
  // with the updated report. "Generate subject masks" writes it again.
  async function removeSubjectMask(member) {
    const itemId = resolveSavedItemId(activeDataset, member);
    if (!activeDataset?.id || !itemId || typeof removeTrainingDatasetSubjectMask !== "function") {
      throw new Error("Save this dataset item before removing its subject mask.");
    }
    const report = await removeTrainingDatasetSubjectMask(activeDataset.id, itemId);
    setSubjectMasks(report ?? null);
    setDatasetMessage(`Subject mask removed from ${assetDisplayName(member)}.`);
    return report;
  }

  // One-tap smart-crop (sc-6539): synchronously crop the crop-loss-flagged items toward a trainable
  // aspect, then reload the dataset (re-derives selection — re-pointed items become dataset-owned).
  async function smartCropItems(itemIds) {
    if (!itemIds?.length || savingDataset) {
      return;
    }
    setSavingDataset(true);
    setDatasetError("");
    setDatasetMessage("");
    try {
      const saved = await persistDataset();
      if (!saved?.id) {
        setDatasetError("Save the dataset before cropping.");
        return;
      }
      const result = await smartCropTrainingDataset(saved.id, itemIds);
      await openDataset(saved.id);
      setDatasetMessage(`Smart-cropped ${result?.applied ?? itemIds.length} image(s).`);
    } catch (err) {
      setDatasetError(err.message);
    } finally {
      setSavingDataset(false);
    }
  }

  // One-tap EXIF-strip (sc-6539): bake orientation + drop metadata, then reload. The Doctor passes
  // the items whose stored file can still carry metadata (so the action clears once they are stripped
  // to PNG); a `null`/omitted list falls back to every item.
  async function stripExifItems(itemIds = null) {
    if (savingDataset || !activeDataset?.id) {
      return;
    }
    setSavingDataset(true);
    setDatasetError("");
    setDatasetMessage("");
    try {
      const saved = await persistDataset();
      if (!saved?.id) {
        setDatasetError("Save the dataset before stripping metadata.");
        return;
      }
      const result = await stripExifTrainingDataset(saved.id, itemIds ?? null);
      await openDataset(saved.id);
      setDatasetMessage(`Stripped metadata from ${result?.applied ?? 0} image(s).`);
    } catch (err) {
      setDatasetError(err.message);
    } finally {
      setSavingDataset(false);
    }
  }

  async function submitTrainingJob() {
    if (!configValidity.ready || portableFeedbackBlocks(trainingFeedback) || submittingJob) {
      return;
    }
    setSubmittingJob(true);
    setConfigError("");
    setConfigMessage("");
    const submissionEpoch = trainingSubmissionEpochRef.current;
    try {
      // The dry-run mode selector is gone (sc-10492); the studio only ever queues a
      // real training job. The API still accepts dryRun, so send it explicitly.
      const dryRun = false;
      const snapshot = trainingConfigSnapshot({
        activeDataset,
        configDraft,
        selectedPreset,
        selectedTarget,
        dryRun,
        trainingLane: trainingLaneFromCapabilities(macCapabilities),
      });
      const job = await createTrainingJob(trainingRequest);
      // Compare with the request captured by this submission, rather than clearing
      // customization tracking: the user can keep editing while enqueue is pending.
      if (job?.id && submissionEpoch === trainingSubmissionEpochRef.current) {
        queuedTrainingRequestRef.current = { projectId: activeProject?.id, requestKey: trainingRequestKey };
      }
      setConfigSnapshot(snapshot);
      setConfigMessage(`Queued training job ${job?.id ?? ""}`.trim() + ". Track it in the Queue.");
    } catch (err) {
      setConfigError(err.message);
    } finally {
      setSubmittingJob(false);
    }
  }

  // sc-8942 (F-140): one cohesive bundle of the Dataset Doctor readout props, shaped like
  // the DatasetDoctorReadout signature. Both the Dataset editor and Configure-job panels
  // take this single prop instead of the eight individually-threaded props they each used
  // to mirror.
  //
  // sc-11164 (F-005): the six fix-action handlers are recreated every render (function
  // declarations are NOT stable across renders), so memoizing the bundle on
  // `[readiness, readinessLoading]` used to FREEZE the handler instances from the render at
  // which readiness last resolved. Every handler calls `persistDataset()`, which closes over
  // the live `selectedAssetIds` / `captionDraftById` / `draftName` / `associatedCharacterId`;
  // readiness only refetches on dataset-version change, so any image-add or caption-edit made
  // since the last save was invisible to the frozen handlers — clicking a Doctor fix saved the
  // stale pre-edit snapshot and `setActiveDataset(saved)` then reverted the newer edits.
  //
  // Fix: bridge the handlers through a ref that is repointed at the latest closures every
  // render (the same ref-bridge pattern ImageEditor uses for its tool callbacks). The memo now
  // closes over stable wrappers that read `doctorHandlersRef.current`, so consumers keep a
  // referentially-stable bundle while the handlers always see current state.
  const doctorHandlersRef = useRef({});
  doctorHandlersRef.current = {
    onRemoveDuplicates: removeDuplicates,
    onDeleteSelected: removeDatasetImages,
    onUpscaleLowRes: upscaleLowRes,
    onSmartCrop: smartCropItems,
    onStripExif: stripExifItems,
    onAnalyzeDataset: analyzeDataset,
    onAnalyzeFaces: analyzeFaces,
  };
  const datasetDoctor = useMemo(
    () => ({
      report: readiness,
      loading: readinessLoading,
      progress: readinessProgress,
      onRemoveDuplicates: (...args) => doctorHandlersRef.current.onRemoveDuplicates(...args),
      onDeleteSelected: (...args) => doctorHandlersRef.current.onDeleteSelected(...args),
      onUpscaleLowRes: (...args) => doctorHandlersRef.current.onUpscaleLowRes(...args),
      onSmartCrop: (...args) => doctorHandlersRef.current.onSmartCrop(...args),
      onStripExif: (...args) => doctorHandlersRef.current.onStripExif(...args),
      onAnalyzeDataset: (...args) => doctorHandlersRef.current.onAnalyzeDataset(...args),
      onAnalyzeFaces: (...args) => doctorHandlersRef.current.onAnalyzeFaces(...args),
    }),
    // The wrappers are stable (they only read the ref); the bundle need only change when the
    // report, its loading flag or its progress changes.
    [readiness, readinessLoading, readinessProgress],
  );

  const sessionHandlers = useLatestHandlers({
    onRefreshDatasets, startNewDataset, openDataset, setDraftName, discardDraft,
    setAddDialogOpen, setRenamePrefix, applyOrderedNames, setCaptionDialog, saveDataset,
    removeUnavailableAsset, importParquetDataset, handleDeleteDataset, handleMoveDataset, setItemReferences, addItemReferences,
    importItemReferences, setEditPairsMode, onPreview, updateCaption, addAssets, handleImport,
    updateCaptionSetting, runCaptionJob, toggleCaptionExtraOption, toggleItemQualityAck, setActiveView,
    cancelDatasetImport, uploadPreparedBundle, removePreparedBundle, generateSubjectMasks, uploadSubjectMask,
    removeSubjectMask,
    onToggleHoldout: (id, on) => setHoldoutById((current) => ({ ...current, [id]: on })),
    onDownloadCaptionModel,
  });

  const datasetSession = useMemo(() => ({
    loadingDatasets, onRefreshDatasets: sessionHandlers.onRefreshDatasets, busyDatasetId, datasetThumbAsset,
    datasets, startNewDataset: sessionHandlers.startNewDataset, openDataset: sessionHandlers.openDataset, activeDataset, selectedDatasetId,
    datasetsError, datasetError, datasetMessage, draftName, setDraftName: sessionHandlers.setDraftName,
    dirty, discardDraft: sessionHandlers.discardDraft, setAddDialogOpen: sessionHandlers.setAddDialogOpen, renamePrefix, setRenamePrefix: sessionHandlers.setRenamePrefix,
    renaming, memberAssets, applyOrderedNames: sessionHandlers.applyOrderedNames, setCaptionDialog: sessionHandlers.setCaptionDialog, health,
    canSave, saveValidity, saveDataset: sessionHandlers.saveDataset, savingDataset, unavailableAssetIds, removeUnavailableAsset: sessionHandlers.removeUnavailableAsset, onImportParquet: sessionHandlers.importParquetDataset,
    onDeleteDataset: sessionHandlers.handleDeleteDataset, deletingDataset,
    onMoveDataset: moveTrainingDataset ? sessionHandlers.handleMoveDataset : undefined, movingDataset, destinationWorkspaces, savedDraft,
  }), [loadingDatasets, sessionHandlers, busyDatasetId, datasetThumbAsset, datasets, activeDataset, selectedDatasetId,
  datasetsError, datasetError, datasetMessage, draftName, dirty, renamePrefix, renaming, memberAssets, health,
  canSave, saveValidity, savingDataset, unavailableAssetIds, deletingDataset, moveTrainingDataset, movingDataset, destinationWorkspaces, savedDraft]);
  const editPairSession = useMemo(() => ({
    referenceCap: datasetReferenceLimit, referenceDraftById, setItemReferences: sessionHandlers.setItemReferences, addItemReferences: sessionHandlers.addItemReferences, importItemReferences: sessionHandlers.importItemReferences, editPairsMode, setEditPairsMode: sessionHandlers.setEditPairsMode,
  }), [datasetReferenceLimit, referenceDraftById, sessionHandlers, editPairsMode]);
  const captionDownloadAvailable = Boolean(onDownloadCaptionModel);
  const captionSession = useMemo(() => ({
    captionDraftById, namedCaptionsById, holdoutById,
    onToggleHoldout: irisHoldoutAvailable ? sessionHandlers.onToggleHoldout : undefined, onPreview: sessionHandlers.onPreview, updateCaption: sessionHandlers.updateCaption, captioning, addDialogOpen,
    selectedAssetIds, addAssets: sessionHandlers.addAssets, handleImport: sessionHandlers.handleImport, captionDialog, updateCaptionSetting: sessionHandlers.updateCaptionSetting, runCaptionJob: sessionHandlers.runCaptionJob, toggleCaptionExtraOption: sessionHandlers.toggleCaptionExtraOption,
    displayedCaptionPrompt, captionSettings, captionModelMissing, onDownloadCaptionModel: captionDownloadAvailable ? sessionHandlers.onDownloadCaptionModel : undefined, captionModelSizeLabel,
    captionModelName: captionModel?.name ?? "JoyCaption",
    loopCaptionModel, onDownloadLoopModel: createModelDownloadJob,
  }), [captionDownloadAvailable, captionDraftById, namedCaptionsById, holdoutById, irisHoldoutAvailable,
  sessionHandlers, captioning, addDialogOpen, selectedAssetIds, captionDialog, displayedCaptionPrompt,
  captionSettings, captionModelMissing, captionModelSizeLabel, captionModel, loopCaptionModel, createModelDownloadJob]);
  const doctorSession = useMemo(() => ({
    datasetDoctor, readinessByKey, onToggleItemAck: sessionHandlers.toggleItemQualityAck,
  }), [datasetDoctor, readinessByKey, sessionHandlers]);
  const config = useMemo(() => ({
    imageAssets, characters, associatedCharacterId, setActiveView: sessionHandlers.setActiveView,
    importingAssets, importProgress, onCancelImport: sessionHandlers.cancelDatasetImport, gpuOptions, onUploadPreparedBundle: sessionHandlers.uploadPreparedBundle,
    onRemovePreparedBundle: sessionHandlers.removePreparedBundle,
    onIrisSidecar: activeDataset?.id ? irisSidecar : undefined,
  }), [imageAssets, characters, associatedCharacterId, sessionHandlers, importingAssets, importProgress, gpuOptions, activeDataset, irisSidecar]);
  const maskSession = useMemo(() => ({
    projectId: activeProject?.id,
    report: subjectMasks,
    onGenerateMasks: sessionHandlers.generateSubjectMasks,
    onUploadMask: sessionHandlers.uploadSubjectMask,
    onRemoveMask: sessionHandlers.removeSubjectMask,
  }), [activeProject, subjectMasks, sessionHandlers]);
  // The help icon follows the action row, or opens "Before you start" while a message covers the
  // page: locked, no workspace, or the base-model gate (which New training and Data Sets sit behind).
  const pageGated = !authenticated || !activeProject
    || (!trainingReady && (datasetLibraryMode || trainingAction === "new"));
  useHelpSubView(trainingStudioHelp, {
    gate: !datasetLibraryMode && pageGated ? "setup" : null,
    action: !datasetLibraryMode && !pageGated ? trainingAction : null,
  });
  useHelpSubView(dataSetsHelp, { gate: datasetLibraryMode && pageGated ? "setup" : null });

  return (
    <section className="page-frame training-studio">
      <div className="training-studio-shell">
        {/* Both modes are named by the topbar and lead straight into their work-panel
            (page-frame standard, sc-10481). */}
        {!authenticated ? (
          <div className="training-empty-state" role="status">
            <Icon.Train size={24} />
            <div>
              <strong>Pairing required</strong>
              <span>Unlock SceneWorks to load project datasets.</span>
              <HelpLink topic="training-studio" anchor="before-you-start" />
            </div>
          </div>
        ) : !activeProject ? (
          <div className="training-empty-state" role="status">
            <Icon.Folder size={24} />
            <div>
              <strong>No workspace open</strong>
              <span>Create or select a workspace before building a training dataset.</span>
              <HelpLink topic="workspaces" />
            </div>
          </div>
        ) : (
          <>
            {!datasetLibraryMode ? (
              <div className="training-run-actions" role="group" aria-label="Training action">
                <button className={trainingAction === "new" ? "primary-action" : "secondary-action"}
                  type="button" aria-pressed={trainingAction === "new"}
                  onClick={() => {
                    setTrainingAction("new");
                    setConfigDraft((current) => ({ ...current, resumeFromJobId: "", loadFromJobId: "" }));
                  }}>New training</button>
                <button className={trainingAction === "continue" ? "primary-action" : "secondary-action"}
                  type="button" aria-pressed={trainingAction === "continue"}
                  onClick={() => setTrainingAction("continue")}>Continue training</button>
                {/* SW-6056: build a MiniMax-H3 RefMod (a saved reference latent) — its own job
                    type and catalog, not a training target. */}
                <button className={trainingAction === "refmod" ? "primary-action" : "secondary-action"}
                  type="button" aria-pressed={trainingAction === "refmod"}
                  onClick={() => setTrainingAction("refmod")}>RefMod</button>
              </div>
            ) : null}
            {!datasetLibraryMode && trainingAction === "refmod" ? (
              <RefModPanel key={activeProject.id} />
            ) : (
            <ModelAvailabilityGate
              ready={trainingReady || (!datasetLibraryMode && trainingAction === "continue")}
              initializing={modelCatalogStatus === "idle" || modelCatalogStatus === "loading"}
              title="Training needs a trainable base model"
              description={<>LoRA training needs a downloaded base model (e.g. Z-Image-Turbo or SDXL). Download one to get started. <HelpLink topic="training-studio" anchor="before-you-start" /></>}
              offers={trainingOffers}
              downloadJobs={trainingDownloadJobs}
              onDownload={installTrainingBase}
              onOpenModels={() => setActiveView("Models")}
              onOpenQueue={() => setActiveView("Queue")}
            >
            {datasetLibraryMode ? (
              <DatasetEditorPanel
                datasetSession={datasetSession}
                editPairSession={editPairSession}
                captionSession={captionSession}
                doctorSession={doctorSession}
                config={config}
                maskSession={maskSession}
              />
            ) : trainingAction === "continue" ? (
              <TrainingRunHistory key={activeProject.id} projectId={activeProject.id} token={token}
                refreshKey={savedTrainingRefreshKey}
                renderRuns={(savedJobs, { onRemove, removing, removeDisabled }) => (
                  <TrainingRunCards jobs={savedJobs} projectId={activeProject.id} token={token} completed
                    onRemove={onRemove} removing={removing} removeDisabled={removeDisabled}
                    onResumeIris={resumeIrisRunInNewTraining} canResumeIris={canResumeIrisRun}
                    onPreview={setPreviewAsset}
                    onContinueTraining={jobAction ? (job, additionalSteps) => jobAction(job, "continue-training", { body: { additionalSteps } }) : undefined}
                    onRetry={jobAction ? (job, payload) => jobAction(job, "retry", { body: payload ?? {} }) : undefined} />
                )} />
            ) : (
              <>
                {trainedLoraOffer ? (
                  <TrainedLoraOfferCard
                    attaching={attachingTrainedLora}
                    error={
                      trainedLoraOfferError?.jobId === trainedLoraOffer.jobId ? trainedLoraOfferError.message : ""
                    }
                    offer={trainedLoraOffer}
                    onAccept={acceptTrainedLoraOffer}
                    onDecline={declineTrainedLoraOffer}
                  />
                ) : null}
                <ConfigureJobPanel
                  setActiveView={setActiveView}
                  missingControlModels={missingControlModels}
                  missingTrainingAdapterModels={missingTrainingAdapterModels}
                  missingSubjectSegmenterModels={missingSubjectSegmenterModels}
                  targetLicense={selectedTargetLicense}
                  licenseAcknowledged={licenseAcknowledged}
                  onLicenseAcknowledgedChange={setLicenseAcknowledged}
                  controlModelDownloadJobs={trainingDownloadJobs}
                  onDownloadModel={createModelDownloadJob}
                  onOpenModels={() => setActiveView("Models")}
                  onOpenQueue={() => setActiveView("Queue")}
                  onCancelJob={jobAction ? (job) => jobAction(job, "cancel") : undefined}
                  configValidity={configValidity}
                  trainingRefusal={trainingRefusal}
                  trainingFeedback={trainingFeedback}
                  trainingTargetsError={trainingTargetsError}
                  trainingPresetsError={trainingPresetsError}
                  configError={configError}
                  configMessage={configMessage}
                  selectedTarget={selectedTarget}
                  setSelectedTargetId={setSelectedTargetId}
                  trainingTargets={trainingTargets}
                  macTargetBlocked={macTargetBlocked}
                  targetBlockedLabel={targetBlockedLabel}
                  updateSelectedPreset={updateSelectedPreset}
                  updateQualityTier={updateQualityTier}
                  selectedPreset={selectedPreset}
                  targetPresets={targetPresets}
                  openDataset={openDataset}
                  activeDataset={activeDataset}
                  datasets={datasets}
                  updateConfigDraft={updateConfigDraft}
                  configDraft={configDraft}
                  outputScopes={outputScopes}
                  qualityTiers={qualityTiers}
                  gpuOptions={gpuOptions}
                  showAdvancedConfig={showAdvancedConfig}
                  setShowAdvancedConfig={setShowAdvancedConfig}
                  showNetworkType={showNetworkType}
                  networkTypeOptions={networkTypeOptions}
                  baseTierOptions={baseTierOptions}
                  macLokrOnWanBlocked={macLokrOnWanBlocked}
                  isLokrNetwork={isLokrNetwork}
                  isFullFinetune={isFullFinetune}
                  visibleOptimizerOptions={visibleOptimizerOptions}
                  visibleLrSchedulerOptions={visibleLrSchedulerOptions}
                  showTrainingAdapter={showTrainingAdapter}
                  trainingAdapter={trainingAdapter}
                  visibleTrainingAdapterVersions={visibleTrainingAdapterVersions}
                  visibleResolutionOptions={visibleResolutionOptions}
                  submittingJob={submittingJob}
                  resetConfigDefaults={resetConfigDefaults}
                  submitTrainingJob={submitTrainingJob}
                  configSnapshot={configSnapshot}
                  datasetDoctor={datasetDoctor}
                  irisContext={irisContext}
                  subjectMaskReport={subjectMasks}
                  onGenerateSubjectMasks={generateSubjectMasks}
                />
                <TrainingLiveProgress
                  jobs={activeTrainingJobs}
                  projectId={activeProject?.id}
                  token={token}
                  onCancel={jobAction ? (job) => jobAction(job, "cancel") : undefined}
                  onPreview={setPreviewAsset}
                />
              </>
            )}
            </ModelAvailabilityGate>
            )}
          </>
        )}
      </div>
    </section>
  );
}
