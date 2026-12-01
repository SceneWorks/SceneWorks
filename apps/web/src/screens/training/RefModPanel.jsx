import React, { useCallback, useEffect, useMemo, useState } from "react";
import { useAppContext } from "../../context/AppContext.js";
import { refModsApi } from "../../api/refModsResources.js";
import { isAbortError } from "../../api.js";
import { errorMessage } from "../../errorMessage.js";
import { MediaSourcePickerField } from "../../components/AssetPicker.jsx";
import { WorkPanel } from "../../components/WorkPanel.jsx";
import { WorkerProgressCard } from "../../components/WorkerProgressCard.jsx";
import { useRefModCatalog } from "../../hooks/useRefModCatalog.js";
import { RefModLibrary } from "../../components/RefModLibrary.jsx";
import { terminalStatuses } from "../../jobTypes.js";
import { RefModBatchItems } from "./RefModBatchItems.jsx";
import {
  REFMOD_BATCH_MAX_ITEMS,
  batchBody,
  batchPreviewBody,
  batchPreviewError,
  isRefModBatchJob,
  REFMOD_CANVAS,
  REFMOD_CONCEPT_TYPES,
  REFMOD_CROPS,
  REFMOD_FRAME_SNAPS,
  REFMOD_LATENT_FRAMES,
  REFMOD_LOAD_BOUNDS,
  REFMOD_MAX_INPUTS,
  REFMOD_MAX_TOKENS,
  REFMOD_METHODS,
  REFMOD_MULTIPLIER,
  REFMOD_POOL,
  REFMOD_REFINE_STEPS,
  REFMOD_SHORT_EDGE,
  completedRefModJobsKey,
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

function NumberField({ label, field, draft, update, bounds, step }) {
  return (
    <label>
      {label}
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
    setPreviewAsset,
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

  // Concept descriptions come from the engine through the API; the local copy renders until then.
  useEffect(() => {
    const controller = new AbortController();
    refModsApi
      .options(token, { signal: controller.signal })
      .then((options) => {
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
  }, [token]);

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

  const draftError = recipeDraftError(draft) || loadDraftError(load);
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
  const refreshKey = completedRefModJobsKey(jobs);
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
    setInputs((current) => [...current, ...items.map((item) => ({ ...item, key: nextInputKey() }))].slice(0, REFMOD_MAX_INPUTS));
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
              <legend>Training datasets (one RefMod each)</legend>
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
            <legend>Sources (in order)</legend>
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
            <legend>Subject mask</legend>
            <label>
              Mask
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
            <legend>Preset</legend>
            <div className="training-config-grid">
              <label>
                Creation preset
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
            <legend>Recipe</legend>
            <div className="training-config-grid">
              {batching ? null : (
                <label>
                  Name
                  <input onChange={(event) => update("name", event.target.value)} placeholder="e.g. Ada portraits" value={draft.name} />
                </label>
              )}
              <label>
                Concept
                <select onChange={(event) => update("conceptType", event.target.value)} value={draft.conceptType}>
                  {concepts.map((item) => (
                    <option key={item.id} value={item.id}>{item.label}</option>
                  ))}
                </select>
              </label>
              <label>
                Description
                <input onChange={(event) => update("description", event.target.value)} value={draft.description} />
              </label>
              <label>
                Tags
                <input onChange={(event) => update("tags", event.target.value)} placeholder="comma, separated" value={draft.tags} />
              </label>
              <label>
                Method
                <select onChange={(event) => setDraft((current) => withMethod(current, event.target.value))} value={method}>
                  {REFMOD_METHODS.map(([value, label]) => (
                    <option key={value} value={value}>{label}</option>
                  ))}
                </select>
              </label>
              <NumberField bounds={REFMOD_SHORT_EDGE} draft={draft} field="shortEdge" label="Short edge (px)" update={update} />
              <NumberField bounds={REFMOD_MAX_TOKENS} draft={draft} field="maxTokens" label="Token budget" update={update} />
              <NumberField bounds={REFMOD_MULTIPLIER} draft={draft} field="multiplier" label="Repetition" update={update} />
              <NumberField bounds={REFMOD_LATENT_FRAMES} draft={draft} field="latentFrames" label="Latent frames per video" update={update} />
              <label>
                Frame snap
                <select onChange={(event) => update("frameSnap", event.target.value)} value={draft.frameSnap}>
                  {REFMOD_FRAME_SNAPS.map(([value, label]) => (
                    <option key={value} value={value}>{label}</option>
                  ))}
                </select>
              </label>
              <NumberField bounds={{ min: 0, max: 1 }} draft={draft} field="dedupThreshold" label="Near-duplicate threshold" step={0.01} update={update} />
              <NumberField bounds={{ min: 0, max: 1 }} draft={draft} field="backgroundRetention" label="Background retention (masked)" step={0.05} update={update} />
              {training ? (
                <>
                  <NumberField bounds={REFMOD_POOL} draft={draft} field="poolH" label="Pool height" update={update} />
                  <NumberField bounds={REFMOD_POOL} draft={draft} field="poolW" label="Pool width" update={update} />
                  <NumberField bounds={REFMOD_REFINE_STEPS} draft={draft} field="refineSteps" label="Refinement steps" update={update} />
                  <NumberField bounds={{ min: 0.0001, max: 1 }} draft={draft} field="refineLr" label="Refinement learning rate" step={0.001} update={update} />
                </>
              ) : (
                <>
                  <label>
                    Canvas
                    <select onChange={(event) => update("canvasKind", event.target.value)} value={draft.canvasKind}>
                      <option value="firstSource">First source&apos;s size</option>
                      <option value="fixed">Fixed size</option>
                    </select>
                  </label>
                  {draft.canvasKind === "fixed" ? (
                    <>
                      <NumberField bounds={REFMOD_CANVAS} draft={draft} field="canvasWidth" label="Canvas width" update={update} />
                      <NumberField bounds={REFMOD_CANVAS} draft={draft} field="canvasHeight" label="Canvas height" update={update} />
                    </>
                  ) : null}
                  <label>
                    Fit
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
            <legend>Loading</legend>
            <div className="training-config-grid">
              <label>
                Folder max items
                <input max={REFMOD_LOAD_BOUNDS.maxItems.max} min={REFMOD_LOAD_BOUNDS.maxItems.min}
                  onChange={(event) => updateLoad("maxItems", event.target.value)} type="number" value={load.maxItems} />
              </label>
              <label>
                Max frames per video
                <input max={REFMOD_LOAD_BOUNDS.maxFrames.max} min={REFMOD_LOAD_BOUNDS.maxFrames.min}
                  onChange={(event) => updateLoad("maxFrames", event.target.value)} type="number" value={load.maxFrames} />
              </label>
              <label>
                Max edge (videos, GIFs, folder files)
                <input max={REFMOD_LOAD_BOUNDS.maxEdge.max} min={REFMOD_LOAD_BOUNDS.maxEdge.min} step={REFMOD_LOAD_BOUNDS.maxEdge.step}
                  onChange={(event) => updateLoad("maxEdge", event.target.value)} type="number" value={load.maxEdge} />
              </label>
              <label>
                GIFs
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
        <RefModLibrary
          error={catalogError}
          onReuseRecipe={(refMod) => {
            setDraft(draftFromRecipe({ ...refMod.recipe, name: "" }));
            if (refMod.load) setLoad({ ...defaultLoadOptions(), ...refMod.load });
          }}
          onUse={sendRefModToVideo ? (refMod) => sendRefModToVideo(refMod) : undefined}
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
