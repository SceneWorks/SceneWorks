import React, { useCallback, useEffect, useMemo, useState } from "react";
import { useAppContext } from "../../context/AppContext.js";
import { refModsApi } from "../../api/refModsResources.js";
import { isAbortError } from "../../api.js";
import { errorMessage } from "../../errorMessage.js";
import { formatBytes } from "../../formatting.js";
import { MediaSourcePickerField } from "../../components/AssetPicker.jsx";
import { WorkPanel } from "../../components/WorkPanel.jsx";
import { WorkerProgressCard } from "../../components/WorkerProgressCard.jsx";
import { useRefModCatalog } from "../../hooks/useRefModCatalog.js";
import { RefModLibrary } from "../../components/RefModLibrary.jsx";
import { InfoTip } from "../../components/InfoTip.jsx";
import { RefModGuideLink } from "../../components/RefModGuide.jsx";
import { terminalStatuses } from "../../jobTypes.js";
import { RefModBatchItems } from "./RefModBatchItems.jsx";
import {
  REFMOD_BATCH_MAX_ITEMS,
  batchBody,
  batchPreviewBody,
  batchPreviewError,
  isRefModBatchJob,
  REFMOD_CONCEPT_TYPES,
  REFMOD_CROPS,
  REFMOD_DEFAULT_BOUNDS,
  REFMOD_FRAME_SNAPS,
  REFMOD_METHODS,
  completedRefModJobsKey,
  refModBounds,
  creationBody,
  loadForApi,
  previewBody,
  writtenTags,
  defaultLoadOptions,
  describePlan,
  describePlannedSource,
  draftFromRecipe,
  identityPresetRecipe,
  isRefModJob,
  loadDraftError,
  recipeDraftError,
  recipeForApi,
  recipeMethod,
  withMethod,
} from "../../refMods.js";

const PREVIEW_DEBOUNCE_MS = 300;

let inputKeySeed = 0;
const nextInputKey = () => `input-${(inputKeySeed += 1)}`;

function inputLabel(input, assetsById, datasetsById) {
  if (input.kind === "dataset") return `Dataset: ${datasetsById.get(input.datasetId)?.name ?? input.datasetId}`;
  if (input.kind === "folder") return `Folder: ${input.path}`;
  return assetsById.get(input.assetId)?.displayName ?? input.assetId;
}

// Field help, consistent with docs/refmods.md ("Creating a RefMod"); each fieldset's Guide link
// opens that guide at the matching section.
const HELP = {
  concept: "What the RefMod represents. With the description it builds the prompt hint Video Studio offers.",
  description: "Free text for the prompt hint (concept: description). It never changes the extraction.",
  tags: "Comma-separated, up to 32 tags of 64 characters, written after the automatic tags (sources, repeat, mask).",
  method:
    "Encode stores the full-resolution encode: best identity, most tokens. Pooled averages each source to a small grid: fewest tokens. Refined optimizes that grid toward the full encode: slower to create.",
  shortEdge:
    "Target short edge, downscale only, sides snapped to 32 px. A source under 320 px is upscaled to 320. Empty uses the default.",
  maxTokens:
    "Most tokens the RefMod injects; any whole number. Tokens = frames × (H/2) × (W/2). Over budget, near-duplicate frames are dropped, then frames are resampled evenly. 0 leaves only the 65,536-token file bound.",
  multiplier: "Tiles the whole source stack along time 1–10 times, multiplying its tokens, before the token budget applies.",
  latentFrames:
    "Encode: pixel frames sampled evenly from each video. Training: the most pooled latent frames kept per video. A still is one frame.",
  frameSnap:
    "Trims each video's frame count before the VAE, keeping the first frames: 4k+1 (upstream node), none (upstream CLI), or 17k+5 (ComfyUI's H3 reference node; needs at least 5 frames).",
  dedupThreshold:
    "When fitting the budget, a frame whose relative difference from the last kept frame is below this is dropped. 0 keeps every frame.",
  backgroundRetention: "With a mask: how much of the unmasked area survives. 0 blurs it fully; 1 makes the mask have no effect.",
  pool: "Training-mode grid (even, 2–64). It follows the first source's aspect; a grid below 16 averages away facial detail.",
  refineSteps: "Adam steps that fit the pooled grid to the full encode. 0 is pooled; the refined preset uses 500.",
  refineLr: "Refinement learning rate: above 0, at most 1 (default 0.02).",
  canvas:
    "First source's size fits every source onto the first source's resize target (one source keeps its own). Fixed size fits every source onto exactly width × height.",
  crop: "Center crop covers the canvas and crops the overflow; Stretch distorts the aspect to fill it. No effect without a shared canvas.",
  mask:
    "White keeps, black blurs. Dataset subject masks use the masks drawn in the dataset editor; a source without one is extracted unmasked.",
  preset: "Applies a full recipe and its load caps. Built-in presets are read-only; save your own to keep every option.",
  maxItems: "Most media files taken from one folder (images first, then videos, by name).",
  maxFrames: "Frames decoded per video, sampled evenly, before frame sampling and the frame snap.",
  maxEdge:
    "Longest edge after the load-time downscale of videos, folder files and GIFs read with every frame. A library or dataset GIF read as a still is not capped here.",
  gifFrames: "A GIF is a still (its first frame) or a video (every frame).",
};

// SW-7370: which model the job loads the H3 VAE encoder from. MiniMax-H3 References and
// MiniMax-H3-Image install the same one, so creation needs either; with neither, the job downloads
// the one the API chose before it encodes. The API refuses a job while the license of the model it
// loads from is not accepted.
function EncoderSource({ encoder, onOpenModels }) {
  const chosen = encoder?.options?.find((option) => option.model === encoder.model);
  if (!chosen) return null;
  if (chosen.installed && chosen.licenseRequired) {
    return (
      <div className="inline-warning" aria-label="RefMod encoder" role="status">
        <p>
          {chosen.name} is installed and supplies the VAE, but its license is not accepted yet. Accept it in the Model Manager
          before creating RefMods.
        </p>
        <button className="secondary-action" onClick={onOpenModels} type="button">Open Models</button>
      </div>
    );
  }
  if (chosen.installed) {
    return (
      <p className="training-field-hint" aria-label="RefMod encoder">
        Encodes with the VAE installed by {chosen.name}. No other model is needed to create RefMods.{" "}
        <RefModGuideLink section="which-model-you-need" />
      </p>
    );
  }
  const others = encoder.options.filter((option) => option !== chosen);
  return (
    <div className="inline-warning" aria-label="RefMod encoder" role="status">
      <p>
        RefMod creation needs the VAE from {encoder.options.map((option) => option.name).join(" or ")}, and none is installed.
        Creating a RefMod now first downloads it from {chosen.name} ({formatBytes(chosen.sizeBytes, { fallback: "size unknown" })}).
        {others.length ? ` To use ${others.map((option) => option.name).join(" or ")} instead, download it in the Model Manager first.` : ""}
      </p>
      <button className="secondary-action" onClick={onOpenModels} type="button">Open Models</button>
    </div>
  );
}

function NumberField({ label, field, draft, update, bounds, step, help }) {
  return (
    <label>
      {label}
      {help ? <InfoTip label={`About ${label}`}>{help}</InfoTip> : null}
      <input
        max={bounds?.max}
        min={bounds?.min}
        onChange={(event) => update(field, event.target.value)}
        step={step ?? bounds?.step ?? 1}
        type="number"
        value={draft[field]}
      />
    </label>
  );
}

// Training Studio → RefMod (SW-6056, SW-6057): build a MiniMax-H3 RefMod — a saved reference latent
// — from an ordered mix of project stills, videos, GIFs, training datasets and project folders, with
// optional subject masks. Every engine extraction control is editable (encode / pooled / refined,
// canvas, crop, pool grid, frame sampling and snap, refinement, repetition, token budget,
// near-duplicate threshold, background retention) and saved creation presets round-trip all of
// them. The preview is the API's engine plan over the sources' headers — exclusions with reasons,
// every crop/frame decision, the latent shape and estimated tokens — with nothing encoded until the
// job runs. Creation is an ordinary `ref_mod_create` job, and saved RefMods live in their own catalog
// with the actual geometry and tokens the extractor recorded.
export function RefModPanel() {
  const {
    activeProject,
    token,
    assets = [],
    characters = [],
    importAsset,
    jobs = [],
    jobAction,
    createRefModJob,
    createRefModBatchJob,
    sendRefModToVideo,
    sendRefModToImage,
    setPreviewAsset,
    setActiveView,
    trainingDatasets = [],
    trainingDatasetsProjectId,
  } = useAppContext();
  const projectId = activeProject?.id;
  const datasets = useMemo(
    () => (trainingDatasetsProjectId === projectId ? trainingDatasets : []),
    [trainingDatasets, trainingDatasetsProjectId, projectId],
  );
  const [inputs, setInputs] = useState([]);
  const [mask, setMask] = useState({ kind: "none", assetId: "", assetIds: [] });
  const [load, setLoad] = useState(() => defaultLoadOptions());
  const [draft, setDraft] = useState(() => identityPresetRecipe());
  const [datasetChoice, setDatasetChoice] = useState("");
  const [folderPath, setFolderPath] = useState("");
  const [preview, setPreview] = useState(null);
  const [previewError, setPreviewError] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [submitError, setSubmitError] = useState("");
  const [submitMessage, setSubmitMessage] = useState("");
  // SW-6058: the library the created RefMod is saved to (global by default, or this project).
  const [saveScope, setSaveScope] = useState("global");
  const [concepts, setConcepts] = useState(REFMOD_CONCEPT_TYPES);
  const [bounds, setBounds] = useState(REFMOD_DEFAULT_BOUNDS);
  const [encoder, setEncoder] = useState(null);
  const [presets, setPresets] = useState([]);
  const [presetId, setPresetId] = useState("builtin_identity");
  const [presetName, setPresetName] = useState("");
  const [presetMessage, setPresetMessage] = useState("");
  const [presetError, setPresetError] = useState("");
  // SW-6061: "single" builds one RefMod from ordered sources; "batch" builds one per selected
  // training dataset with the shared recipe, each named after its dataset unless renamed.
  const [mode, setMode] = useState("single");
  const [batchItems, setBatchItems] = useState([]);
  const [batchPreview, setBatchPreview] = useState(null);
  const [batchPreviewFor, setBatchPreviewFor] = useState("");
  const [batchPreviewErrorText, setBatchPreviewErrorText] = useState("");
  const batching = mode === "batch";

  // A different workspace owns different sources: drop inputs that cannot belong to it.
  useEffect(() => {
    setInputs([]);
    setBatchItems([]);
    setMask({ kind: "none", assetId: "", assetIds: [] });
    setPreview(null);
    setBatchPreview(null);
  }, [projectId]);

  // Concept descriptions and every bound come from the engine through the API; the local copies
  // render until then. A finished creation may have downloaded the VAE, so the encoder is read again.
  const refreshKey = completedRefModJobsKey(jobs);
  useEffect(() => {
    const controller = new AbortController();
    refModsApi
      .options(token, { signal: controller.signal })
      .then((options) => {
        setBounds(refModBounds(options));
        setEncoder(options?.encoder ?? null);
        if (!Array.isArray(options?.concepts)) return;
        setConcepts(
          options.concepts.map((concept) => ({
            ...concept,
            label: REFMOD_CONCEPT_TYPES.find((known) => known.id === concept.id)?.label ?? concept.id,
          })),
        );
      })
      .catch(() => {});
    return () => controller.abort();
  }, [token, refreshKey]);

  const loadPresets = useCallback(
    (signal) =>
      refModsApi
        .presets(token, { signal })
        .then((items) => setPresets(Array.isArray(items) ? items : []))
        .catch((err) => {
          if (isAbortError(err)) return;
          setPresetError(errorMessage(err, "Couldn't load RefMod presets."));
        }),
    [token],
  );
  useEffect(() => {
    const controller = new AbortController();
    loadPresets(controller.signal);
    return () => controller.abort();
  }, [loadPresets]);

  const draftError = recipeDraftError(draft, bounds) || loadDraftError(load, bounds);
  const body = useMemo(
    () => creationBody({ inputs, mask, load, draft, scope: saveScope }),
    [inputs, mask, load, draft, saveScope],
  );
  // The preview ignores name/description/tags (they cannot change the plan), so typing them does
  // not re-probe the sources; a preview counts only for the exact request it was computed for.
  const previewKey = JSON.stringify(previewBody({ inputs, mask, load, draft }));
  const [previewFor, setPreviewFor] = useState("");
  const previewFresh = Boolean(preview) && previewFor === previewKey;
  useEffect(() => {
    if (batching || !projectId || !inputs.length || draftError) {
      setPreview(null);
      setPreviewError("");
      return undefined;
    }
    const controller = new AbortController();
    const timer = setTimeout(() => {
      refModsApi
        .preview(projectId, token, { method: "POST", body: previewKey, signal: controller.signal })
        .then((result) => {
          setPreview(result);
          setPreviewFor(previewKey);
          setPreviewError("");
        })
        .catch((err) => {
          if (isAbortError(err)) return;
          setPreview(null);
          setPreviewError(errorMessage(err, "Couldn't preview the RefMod."));
        });
    }, PREVIEW_DEBOUNCE_MS);
    return () => {
      clearTimeout(timer);
      controller.abort();
    };
  }, [batching, projectId, token, previewKey, inputs.length, draftError]);

  // The batch preview: every selected dataset's plan, or why it cannot be made into a RefMod.
  const batchPreviewKey = JSON.stringify(batchPreviewBody({ items: batchItems, mask, load, draft }));
  const batchPreviewFresh = Boolean(batchPreview) && batchPreviewFor === batchPreviewKey;
  useEffect(() => {
    if (!batching || !projectId || !batchItems.length || draftError) {
      setBatchPreview(null);
      setBatchPreviewErrorText("");
      return undefined;
    }
    const controller = new AbortController();
    const timer = setTimeout(() => {
      refModsApi
        .batchPreview(projectId, token, { method: "POST", body: batchPreviewKey, signal: controller.signal })
        .then((result) => {
          setBatchPreview(result);
          setBatchPreviewFor(batchPreviewKey);
          setBatchPreviewErrorText("");
        })
        .catch((err) => {
          if (isAbortError(err)) return;
          setBatchPreview(null);
          setBatchPreviewErrorText(errorMessage(err, "Couldn't preview the batch."));
        });
    }, PREVIEW_DEBOUNCE_MS);
    return () => {
      clearTimeout(timer);
      controller.abort();
    };
  }, [batching, projectId, token, batchPreviewKey, batchItems.length, draftError]);

  const refModJobs = useMemo(
    () => jobs.filter((job) => isRefModJob(job) && (!job.projectId || job.projectId === projectId)),
    [jobs, projectId],
  );
  const activeJobs = refModJobs.filter((job) => !terminalStatuses.has(job.status));
  // Failed/canceled runs, and completed runs whose RefMod could not be registered (the API records
  // `refModRegistered: false` + `refModRegistrationError`) — a completion with nothing saved.
  const finishedJobs = refModJobs.filter(
    (job) =>
      terminalStatuses.has(job.status) &&
      (job.status !== "completed" || job.result?.refModRegistered === false || isRefModBatchJob(job)),
  );
  const { refMods, status: catalogStatus, error: catalogError, reload } = useRefModCatalog({
    token,
    refreshKey,
    projectId,
  });

  const ready =
    Boolean(projectId) && inputs.length > 0 && draft.name.trim() && !draftError && previewFresh && !previewError;
  const batchRefusal = batchPreviewFresh ? batchPreviewError(batchPreview) : "";
  const batchReady =
    Boolean(projectId) &&
    batchItems.length > 0 &&
    !draftError &&
    batchPreviewFresh &&
    !batchRefusal &&
    !batchPreviewErrorText;

  function toggleBatchDataset(dataset, selected) {
    setBatchItems((current) => {
      if (!selected) return current.filter((item) => item.datasetId !== dataset.id);
      if (current.some((item) => item.datasetId === dataset.id)) return current;
      return [...current, { datasetId: dataset.id, name: "" }].slice(0, REFMOD_BATCH_MAX_ITEMS);
    });
  }
  function renameBatchItem(datasetId, name) {
    setBatchItems((current) => current.map((item) => (item.datasetId === datasetId ? { ...item, name } : item)));
  }
  async function submitBatch() {
    if (!batchReady || submitting) return;
    setSubmitting(true);
    setSubmitError("");
    setSubmitMessage("");
    try {
      const job = await createRefModBatchJob(batchBody({ items: batchItems, mask, load, draft, scope: saveScope }));
      const count = job?.payload?.items?.length ?? batchItems.length;
      setSubmitMessage(`Queued ${count} RefMod${count === 1 ? "" : "s"} in one batch.`);
    } catch (err) {
      setSubmitError(errorMessage(err, "Couldn't queue the RefMod batch."));
    } finally {
      setSubmitting(false);
    }
  }

  function update(field, value) {
    setDraft((current) => ({ ...current, [field]: value }));
  }
  function updateLoad(field, value) {
    setLoad((current) => ({ ...current, [field]: value }));
  }
  function addInputs(items) {
    setInputs((current) => [...current, ...items.map((item) => ({ ...item, key: nextInputKey() }))].slice(0, bounds.inputs.max));
  }
  function addAssets(ids) {
    const present = new Set(inputs.filter((input) => input.kind === "asset").map((input) => input.assetId));
    addInputs((Array.isArray(ids) ? ids : []).filter((id) => !present.has(id)).map((assetId) => ({ kind: "asset", assetId })));
  }
  function move(index, delta) {
    setInputs((current) => {
      const next = [...current];
      const target = index + delta;
      if (target < 0 || target >= next.length) return current;
      [next[index], next[target]] = [next[target], next[index]];
      return next;
    });
  }
  function removeInput(index) {
    setInputs((current) => current.filter((_, position) => position !== index));
  }
  function applyPreset(id) {
    setPresetId(id);
    const preset = presets.find((item) => item.id === id);
    if (!preset) return;
    // A preset sets every recipe option; an unnamed preset keeps the RefMod's current name.
    setDraft((current) => {
      const next = draftFromRecipe(preset.recipe);
      return { ...next, name: next.name || current.name };
    });
    if (preset.load) setLoad({ ...defaultLoadOptions(), ...preset.load });
    setPresetName(preset.builtin ? "" : preset.name);
    setPresetMessage(`Applied “${preset.name}”.`);
    setPresetError("");
  }
  async function savePreset({ asNew }) {
    const name = presetName.trim();
    if (!name) {
      setPresetError("Name the preset first.");
      return;
    }
    const selected = presets.find((item) => item.id === presetId);
    const payload = JSON.stringify({ name, recipe: recipeForApi(draft), load: loadForApi(load) });
    try {
      const saved =
        asNew || !selected || selected.builtin
          ? await refModsApi.presets(token, { method: "POST", body: payload })
          : await refModsApi.preset(selected.id, token, { method: "PATCH", body: payload });
      await loadPresets();
      setPresetId(saved?.id ?? presetId);
      setPresetMessage(`Saved preset “${name}”.`);
      setPresetError("");
    } catch (err) {
      setPresetError(errorMessage(err, "Couldn't save the preset."));
    }
  }
  async function renamePreset() {
    const selected = presets.find((item) => item.id === presetId);
    const name = presetName.trim();
    if (!selected || selected.builtin || !name) return;
    try {
      await refModsApi.preset(selected.id, token, { method: "PATCH", body: JSON.stringify({ name }) });
      await loadPresets();
      setPresetMessage(`Renamed to “${name}”.`);
      setPresetError("");
    } catch (err) {
      setPresetError(errorMessage(err, "Couldn't rename the preset."));
    }
  }
  async function deletePreset() {
    const selected = presets.find((item) => item.id === presetId);
    if (!selected || selected.builtin) return;
    if (!window.confirm(`Delete preset “${selected.name}”?`)) return;
    try {
      await refModsApi.preset(selected.id, token, { method: "DELETE" });
      await loadPresets();
      setPresetId("builtin_identity");
      setPresetName("");
      setPresetMessage(`Deleted preset “${selected.name}”.`);
      setPresetError("");
    } catch (err) {
      setPresetError(errorMessage(err, "Couldn't delete the preset."));
    }
  }
  async function submit() {
    if (!ready || submitting) return;
    setSubmitting(true);
    setSubmitError("");
    setSubmitMessage("");
    try {
      const job = await createRefModJob(body);
      setSubmitMessage(`Queued “${draft.name.trim()}” — RefMod ${job?.payload?.refModId ?? ""}`.trim());
    } catch (err) {
      setSubmitError(errorMessage(err, "Couldn't queue the RefMod."));
    } finally {
      setSubmitting(false);
    }
  }

  const assetsById = useMemo(() => new Map(assets.map((asset) => [asset.id, asset])), [assets]);
  const datasetsById = useMemo(() => new Map(datasets.map((dataset) => [dataset.id, dataset])), [datasets]);
  const method = recipeMethod(draft);
  const training = draft.mode === "training";
  const concept = concepts.find((item) => item.id === draft.conceptType);
  const selectedPreset = presets.find((item) => item.id === presetId);
  const plan = previewFresh ? preview.plan : null;
  const tagsWritten = writtenTags(plan, draft);
  const plannedByInput = useMemo(
    () => new Map((plan?.sources ?? []).map((source) => [source.label + source.inputIndex, source])),
    [plan],
  );

  return (
    <div className="refmod-studio">
      <WorkPanel
        className="training-config-panel"
        eyebrow="Create a RefMod"
        hint="A RefMod saves your references as a MiniMax-H3 reference latent you can reuse in Video Studio (MiniMax-H3 References → Reference to Video). Add stills, videos, GIFs, datasets or folders in order, adjust the recipe, check the preview, then queue it."
      >
        <div className="training-config-form" aria-label="RefMod recipe">
          <div className="training-run-actions" role="radiogroup" aria-label="RefMod creation mode">
            <label>
              <input checked={!batching} name="refmod-mode" onChange={() => setMode("single")} type="radio" />
              One RefMod from ordered sources
            </label>
            <label>
              <input checked={batching} name="refmod-mode" onChange={() => {
                setMode("batch");
                setMask((current) => (current.kind === "perSource" ? { ...current, kind: "none" } : current));
              }} type="radio" />
              Batch: one RefMod per training dataset
            </label>
          </div>
          {batching ? (
            <fieldset className="refmod-fieldset" aria-label="RefMod batch datasets">
              <legend>Training datasets (one RefMod each) <RefModGuideLink section="batch-creation-and-recovery" /></legend>
              {datasets.length ? (
                <ul className="refmod-batch-datasets">
                  {datasets.map((dataset) => {
                    const item = batchItems.find((entry) => entry.datasetId === dataset.id);
                    const label = dataset.name || dataset.id;
                    return (
                      <li key={dataset.id}>
                        <label>
                          <input checked={Boolean(item)} onChange={(event) => toggleBatchDataset(dataset, event.target.checked)} type="checkbox" />
                          {label}
                        </label>
                        {item ? (
                          <input aria-label={`RefMod name for ${label}`} onChange={(event) => renameBatchItem(dataset.id, event.target.value)}
                            placeholder={label} value={item.name} />
                        ) : null}
                      </li>
                    );
                  })}
                </ul>
              ) : (
                <p className="muted">This project has no training datasets yet.</p>
              )}
              <p className="training-field-hint">
                {batchItems.length} of at most {REFMOD_BATCH_MAX_ITEMS} selected. Every RefMod shares the recipe below and is named
                after its dataset unless you rename it.
              </p>
            </fieldset>
          ) : (
          <fieldset className="refmod-fieldset" aria-label="RefMod sources">
            <legend>Sources (in order) <RefModGuideLink section="sources-and-their-order" /></legend>
            <MediaSourcePickerField
              assets={assets}
              buttonLabel="Add images or GIFs"
              changeLabel="Add images or GIFs"
              characters={characters}
              emptyLabel="Stills and GIFs from the library"
              eyebrow="Training Studio"
              importAsset={importAsset}
              label="Images / GIFs"
              mediaKind="image"
              multiple
              onChange={addAssets}
              projectId={projectId}
              values={[]}
            />
            <MediaSourcePickerField
              assets={assets}
              buttonLabel="Add videos"
              changeLabel="Add videos"
              characters={characters}
              emptyLabel="Clips from the library"
              eyebrow="Training Studio"
              importAsset={importAsset}
              label="Videos"
              mediaKind="video"
              multiple
              onChange={addAssets}
              projectId={projectId}
              values={[]}
              showCharacters={false}
            />
            <div className="training-config-grid">
              <label>
                Training dataset
                <select onChange={(event) => setDatasetChoice(event.target.value)} value={datasetChoice}>
                  <option value="">Choose a dataset…</option>
                  {datasets.map((dataset) => (
                    <option key={dataset.id} value={dataset.id}>{dataset.name || dataset.id}</option>
                  ))}
                </select>
              </label>
              <button className="secondary-action" disabled={!datasetChoice} onClick={() => {
                addInputs([{ kind: "dataset", datasetId: datasetChoice }]);
                setDatasetChoice("");
              }} type="button">Add dataset</button>
              <label>
                Project folder (under assets/ or training/datasets/)
                <input onChange={(event) => setFolderPath(event.target.value)} placeholder="assets/uploads/my-refs" value={folderPath} />
              </label>
              <button className="secondary-action" disabled={!folderPath.trim()} onClick={() => {
                addInputs([{ kind: "folder", path: folderPath.trim().replace(/\/+$/, "") }]);
                setFolderPath("");
              }} type="button">Add folder</button>
            </div>
            {inputs.length ? (
              <ol className="refmod-source-order" aria-label="Source order">
                {inputs.map((input, index) => {
                  const label = inputLabel(input, assetsById, datasetsById);
                  return (
                    <li key={input.key}>
                      <span>{label}</span>
                      <button className="secondary-action" disabled={index === 0} onClick={() => move(index, -1)} type="button"
                        aria-label={`Move ${label} earlier`}>↑</button>
                      <button className="secondary-action" disabled={index === inputs.length - 1} onClick={() => move(index, 1)} type="button"
                        aria-label={`Move ${label} later`}>↓</button>
                      <button className="secondary-action" onClick={() => removeInput(index)} type="button"
                        aria-label={`Remove ${label}`}>✕</button>
                    </li>
                  );
                })}
              </ol>
            ) : (
              <p className="muted">No sources yet.</p>
            )}
          </fieldset>
          )}

          <fieldset className="refmod-fieldset" aria-label="RefMod mask">
            <legend>Subject mask <RefModGuideLink section="subject-masks" /></legend>
            <label>
              Mask
              <InfoTip label="About Mask">{HELP.mask}</InfoTip>
              <select onChange={(event) => setMask((current) => ({ ...current, kind: event.target.value }))} value={mask.kind}>
                <option value="none">No mask</option>
                <option value="broadcast">One mask for every source</option>
                {batching ? null : <option value="perSource">One mask per source (in order)</option>}
                <option value="datasetSubjectMasks">Each dataset item&apos;s subject mask</option>
              </select>
            </label>
            {mask.kind === "broadcast" ? (
              <MediaSourcePickerField assets={assets} buttonLabel="Select mask" characters={characters} clearable
                eyebrow="Training Studio" importAsset={importAsset} label="Mask image (white keeps, black blurs)" mediaKind="image"
                onChange={(id) => setMask((current) => ({ ...current, assetId: id || "" }))} projectId={projectId} value={mask.assetId} />
            ) : null}
            {mask.kind === "perSource" ? (
              <MediaSourcePickerField assets={assets} buttonLabel="Select masks" changeLabel="Edit masks" characters={characters} clearable
                eyebrow="Training Studio" importAsset={importAsset} label="Mask images, one per readable source" mediaKind="image" multiple
                onChange={(ids) => setMask((current) => ({ ...current, assetIds: Array.isArray(ids) ? ids : [] }))} projectId={projectId}
                values={mask.assetIds} />
            ) : null}
          </fieldset>

          <fieldset className="refmod-fieldset" aria-label="RefMod presets">
            <legend>Preset <RefModGuideLink section="presets" /></legend>
            <div className="training-config-grid">
              <label>
                Creation preset
                <InfoTip label="About Creation preset">{HELP.preset}</InfoTip>
                <select onChange={(event) => applyPreset(event.target.value)} value={presetId}>
                  {presets.map((preset) => (
                    <option key={preset.id} value={preset.id}>{preset.builtin ? `${preset.name} (built-in)` : preset.name}</option>
                  ))}
                </select>
              </label>
              <label>
                Preset name
                <input onChange={(event) => setPresetName(event.target.value)} placeholder="e.g. Walk cycle" value={presetName} />
              </label>
            </div>
            <div className="training-run-actions">
              <button className="secondary-action" onClick={() => savePreset({ asNew: true })} type="button">Save as new preset</button>
              <button className="secondary-action" disabled={!selectedPreset || selectedPreset.builtin} onClick={() => savePreset({ asNew: false })} type="button">Update preset</button>
              <button className="secondary-action" disabled={!selectedPreset || selectedPreset.builtin || !presetName.trim()} onClick={renamePreset} type="button">Rename preset</button>
              <button className="secondary-action danger" disabled={!selectedPreset || selectedPreset.builtin} onClick={deletePreset} type="button">Delete preset</button>
            </div>
            {presetError ? <p className="inline-warning">{presetError}</p> : null}
            {presetMessage ? <p className="training-field-hint" role="status">{presetMessage}</p> : null}
          </fieldset>

          <fieldset className="refmod-fieldset" aria-label="RefMod extraction">
            <legend>Recipe <RefModGuideLink section="method-encode-pooled-or-refined" />{" "}<RefModGuideLink section="choosing-a-method-extraction-tradeoffs">Tradeoffs</RefModGuideLink></legend>
            <div className="training-config-grid">
              {batching ? null : (
                <label>
                  Name
                  <input onChange={(event) => update("name", event.target.value)} placeholder="e.g. Ada portraits" value={draft.name} />
                </label>
              )}
              <label>
                Concept
                <InfoTip label="About Concept">{HELP.concept}</InfoTip>
                <select onChange={(event) => update("conceptType", event.target.value)} value={draft.conceptType}>
                  {concepts.map((item) => (
                    <option key={item.id} value={item.id}>{item.label}</option>
                  ))}
                </select>
              </label>
              <label>
                Description
                <InfoTip label="About Description">{HELP.description}</InfoTip>
                <input onChange={(event) => update("description", event.target.value)} value={draft.description} />
              </label>
              <label>
                Tags
                <InfoTip label="About Tags">{HELP.tags}</InfoTip>
                <input onChange={(event) => update("tags", event.target.value)} placeholder="comma, separated" value={draft.tags} />
              </label>
              <label>
                Method
                <InfoTip label="About Method">{HELP.method}</InfoTip>
                <select onChange={(event) => setDraft((current) => withMethod(current, event.target.value))} value={method}>
                  {REFMOD_METHODS.map(([value, label]) => (
                    <option key={value} value={value}>{label}</option>
                  ))}
                </select>
              </label>
              <NumberField bounds={bounds.shortEdge} draft={draft} field="shortEdge" help={HELP.shortEdge} label="Short edge (px)" update={update} />
              <NumberField bounds={bounds.maxTokens} draft={draft} field="maxTokens" help={HELP.maxTokens} label="Token budget" update={update} />
              <NumberField bounds={bounds.multiplier} draft={draft} field="multiplier" help={HELP.multiplier} label="Repetition" update={update} />
              <NumberField bounds={bounds.latentFrames} draft={draft} field="latentFrames" help={HELP.latentFrames} label="Latent frames per video" update={update} />
              <label>
                Frame snap
                <InfoTip label="About Frame snap">{HELP.frameSnap}</InfoTip>
                <select onChange={(event) => update("frameSnap", event.target.value)} value={draft.frameSnap}>
                  {REFMOD_FRAME_SNAPS.map(([value, label]) => (
                    <option key={value} value={value}>{label}</option>
                  ))}
                </select>
              </label>
              <NumberField bounds={bounds.dedupThreshold} draft={draft} field="dedupThreshold" help={HELP.dedupThreshold} label="Near-duplicate threshold" step={0.01} update={update} />
              <NumberField bounds={bounds.backgroundRetention} draft={draft} field="backgroundRetention" help={HELP.backgroundRetention} label="Background retention (masked)" step={0.05} update={update} />
              {training ? (
                <>
                  <NumberField bounds={bounds.pool} draft={draft} field="poolH" help={HELP.pool} label="Pool height" update={update} />
                  <NumberField bounds={bounds.pool} draft={draft} field="poolW" help={HELP.pool} label="Pool width" update={update} />
                  <NumberField bounds={bounds.refineSteps} draft={draft} field="refineSteps" help={HELP.refineSteps} label="Refinement steps" update={update} />
                  <NumberField bounds={{ min: 0.0001, max: bounds.refineLr.max }} draft={draft} field="refineLr" help={HELP.refineLr} label="Refinement learning rate" step={0.001} update={update} />
                </>
              ) : (
                <>
                  <label>
                    Canvas
                    <InfoTip label="About Canvas">{HELP.canvas}</InfoTip>
                    <select onChange={(event) => update("canvasKind", event.target.value)} value={draft.canvasKind}>
                      <option value="firstSource">First source&apos;s size</option>
                      <option value="fixed">Fixed size</option>
                    </select>
                  </label>
                  {draft.canvasKind === "fixed" ? (
                    <>
                      <NumberField bounds={bounds.canvas} draft={draft} field="canvasWidth" label="Canvas width" update={update} />
                      <NumberField bounds={bounds.canvas} draft={draft} field="canvasHeight" label="Canvas height" update={update} />
                    </>
                  ) : null}
                  <label>
                    Fit
                    <InfoTip label="About Fit">{HELP.crop}</InfoTip>
                    <select onChange={(event) => update("crop", event.target.value)} value={draft.crop}>
                      {REFMOD_CROPS.map(([value, label]) => (
                        <option key={value} value={value}>{label}</option>
                      ))}
                    </select>
                  </label>
                </>
              )}
            </div>
            {concept ? <p className="training-field-hint" aria-label="Concept description">{concept.label}: {concept.description}</p> : null}
            <p className="training-field-hint">
              <button className="link-button" onClick={() => {
                setDraft((current) => identityPresetRecipe(current.name, current.description, current.tags));
                setPresetId("builtin_identity");
              }} type="button">
                Reset to identity preset
              </button>
            </p>
          </fieldset>

          <fieldset className="refmod-fieldset" aria-label="RefMod load caps">
            <legend>Loading <RefModGuideLink section="loading-caps" /></legend>
            <div className="training-config-grid">
              <label>
                Folder max items
                <InfoTip label="About Folder max items">{HELP.maxItems}</InfoTip>
                <input max={bounds.load.maxItems.max} min={bounds.load.maxItems.min}
                  onChange={(event) => updateLoad("maxItems", event.target.value)} type="number" value={load.maxItems} />
              </label>
              <label>
                Max frames per video
                <InfoTip label="About Max frames per video">{HELP.maxFrames}</InfoTip>
                <input max={bounds.load.maxFrames.max} min={bounds.load.maxFrames.min}
                  onChange={(event) => updateLoad("maxFrames", event.target.value)} type="number" value={load.maxFrames} />
              </label>
              <label>
                Max edge (videos, GIFs, folder files)
                <InfoTip label="About Max edge">{HELP.maxEdge}</InfoTip>
                <input max={bounds.load.maxEdge.max} min={bounds.load.maxEdge.min} step={bounds.load.maxEdge.step}
                  onChange={(event) => updateLoad("maxEdge", event.target.value)} type="number" value={load.maxEdge} />
              </label>
              <label>
                GIFs
                <InfoTip label="About GIFs">{HELP.gifFrames}</InfoTip>
                <select onChange={(event) => updateLoad("gifFrames", event.target.value)} value={load.gifFrames}>
                  <option value="first">First frame (a still)</option>
                  <option value="all">Every frame (a video)</option>
                </select>
              </label>
            </div>
          </fieldset>

          {draftError ? <p className="inline-warning">{draftError}</p> : null}
          {batching ? (
            <section className="refmod-preview" aria-label="RefMod batch preview">
              <p className="training-field-hint" role="status">
                {batchPreviewFresh
                  ? `${batchPreview.planned} of ${batchPreview.items.length} datasets planned.`
                  : batchItems.length
                    ? batchPreviewErrorText || "Planning the batch…"
                    : "Select datasets to preview the batch."}
              </p>
              {batchRefusal ? <p className="inline-warning">{batchRefusal}</p> : null}
              {batchPreviewFresh ? (
                <ol className="refmod-plan-sources" aria-label="Planned RefMods">
                  {batchPreview.items.map((item) => (
                    <li key={item.datasetId} className={item.status === "refused" ? "muted" : undefined}>
                      <strong>{item.name}</strong> <span className="muted">({item.datasetName})</span>{" "}
                      {item.status === "refused" ? (
                        <span className="inline-warning">cannot be created — {item.error}</span>
                      ) : (
                        <span>
                          {describePlan(item.preview.plan, { exact: item.preview.exact })}
                          {(item.preview.maskWarnings ?? []).length
                            ? ` · ${item.preview.maskWarnings.length} source(s) unmasked`
                            : ""}
                        </span>
                      )}
                    </li>
                  ))}
                </ol>
              ) : null}
            </section>
          ) : (
          <section className="refmod-preview" aria-label="RefMod preview">
            <p className="training-field-hint">
              <RefModGuideLink section="the-preview">About the preview</RefModGuideLink>
            </p>
            <p className="training-field-hint" aria-label="Expected token count" role="status">
              {plan
                ? describePlan(plan, { exact: preview.exact })
                : inputs.length
                  ? previewError || "Planning the RefMod…"
                  : "Add sources to preview the RefMod."}
            </p>
            {plan ? (
              <>
                {tagsWritten.length ? <p className="training-field-hint">Tags written: {tagsWritten.join(" · ")}</p> : null}
                {(preview.maskWarnings ?? []).map((warning) => (
                  <p className="inline-warning" key={warning}>{warning}</p>
                ))}
                {preview.framesEstimated ? (
                  <p className="training-field-hint">Video frame counts are read from the container header; the saved RefMod records the exact count.</p>
                ) : null}
                {(plan.warnings ?? []).map((warning) => (
                  <p className="inline-warning" key={warning}>{warning}</p>
                ))}
                <ol className="refmod-plan-sources" aria-label="Planned sources">
                  {(preview.sources ?? []).map((source, index) => {
                    const planned = plannedByInput.get(source.label + index);
                    const excluded = plan.excluded?.find((item) => item.inputIndex === index);
                    return (
                      <li key={`${source.label}-${index}`} className={source.status === "excluded" ? "muted" : undefined}>
                        <strong>{source.label}</strong>{" "}
                        {source.status === "excluded" || excluded ? (
                          <span className="inline-warning">excluded — {excluded?.reason ?? source.reason}</span>
                        ) : (
                          <span>
                            {source.original ? `${source.original.width}×${source.original.height}` : ""}
                            {source.original?.frames > 1 ? `, ${source.original.frames} frames` : ""}
                            {planned ? ` — ${describePlannedSource(planned)}` : ""}
                          </span>
                        )}
                      </li>
                    );
                  })}
                </ol>
                {preview.skipped?.length ? (
                  <ul className="refmod-plan-skipped" aria-label="Skipped folder entries">
                    {preview.skipped.map((skip) => (
                      <li key={`${skip.folder}/${skip.name}`} className="muted">{skip.folder}/{skip.name}: {skip.reason}</li>
                    ))}
                  </ul>
                ) : null}
              </>
            ) : null}
          </section>
          )}
          <EncoderSource encoder={encoder} onOpenModels={() => setActiveView("Models")} />
          {submitError ? <p className="inline-warning">{submitError}</p> : null}
          {submitMessage ? <p className="inline-success">{submitMessage}</p> : null}
          <div className="training-run-actions">
            <label className="refmod-import-scope">
              Save to
              <select aria-label="Save RefMod to" onChange={(event) => setSaveScope(event.target.value)} value={saveScope}>
                <option value="global">Global library (every project)</option>
                <option value="project">This project only</option>
              </select>
            </label>
            {batching ? (
              <button className="primary-action" disabled={!batchReady || submitting} onClick={submitBatch} type="button">
                {submitting
                  ? "Queuing…"
                  : `Create ${batchItems.length} RefMod${batchItems.length === 1 ? "" : "s"}`}
              </button>
            ) : (
              <button className="primary-action" disabled={!ready || submitting} onClick={submit} type="button">
                {submitting ? "Queuing…" : "Create RefMod"}
              </button>
            )}
          </div>
        </div>
      </WorkPanel>

      {activeJobs.length || finishedJobs.length ? (
        <section className="training-live-panel" aria-label="RefMod jobs">
          <div className="training-live-title">
            <div><p className="eyebrow">Jobs</p><h3>RefMod creation</h3></div>
            <span>{activeJobs.length} active</span>
          </div>
          <div className="training-live-list worker-progress-card-stack">
            {[...activeJobs, ...finishedJobs].map((job) => (
              <WorkerProgressCard
                key={job.id}
                job={job}
                onCancel={jobAction ? (target) => jobAction(target, "cancel") : undefined}
                onRetry={jobAction ? (target) => jobAction(target, "retry", { body: {} }) : undefined}
                onThumbnailClick={setPreviewAsset ? (asset) => setPreviewAsset(asset) : undefined}
                extraActions={
                  isRefModBatchJob(job) ? (
                    <RefModBatchItems
                      job={job}
                      onCreated={reload}
                      onUse={sendRefModToVideo ? (refMod) => sendRefModToVideo(refMod) : undefined}
                      onUseInImage={sendRefModToImage}
                      refMods={refMods}
                      token={token}
                    />
                  ) : job.result?.refModRegistered === false ? (
                    <p className="inline-warning" role="alert">
                      The RefMod was created but could not be saved to the catalog:{" "}
                      {job.result.refModRegistrationError || "unknown error"}
                    </p>
                  ) : null
                }
              />
            ))}
          </div>
        </section>
      ) : null}

      <WorkPanel className="training-config-panel" eyebrow="Saved RefMods" hint="RefMods have their own catalog, separate from LoRAs. Import, inspect, export, rename and relink them here.">
        <p className="training-field-hint">
          <RefModGuideLink section="importing-and-exporting">Importing and exporting RefMods</RefModGuideLink>
        </p>
        <RefModLibrary
          error={catalogError}
          onReuseRecipe={(refMod) => {
            setDraft(draftFromRecipe({ ...refMod.recipe, name: "" }));
            if (refMod.load) setLoad({ ...defaultLoadOptions(), ...refMod.load });
          }}
          onUse={sendRefModToVideo ? (refMod) => sendRefModToVideo(refMod) : undefined}
          onUseInImage={sendRefModToImage}
          projectId={projectId ?? ""}
          refMods={refMods}
          reload={reload}
          status={catalogStatus}
          token={token}
        />
      </WorkPanel>
    </div>
  );
}
