import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { useAppContext } from "../../context/AppContext.js";
import { refModsApi } from "../../api/refModsResources.js";
import { isAbortError } from "../../api.js";
import { appConfirm } from "../../appConfirm.jsx";
import { errorMessage } from "../../errorMessage.js";
import { formatBytes } from "../../formatting.js";
import { MediaSourcePickerField } from "../../components/AssetPicker.jsx";
import { WorkPanel } from "../../components/WorkPanel.jsx";
import { WorkerProgressCard } from "../../components/WorkerProgressCard.jsx";
import { useRefModCatalog } from "../../hooks/useRefModCatalog.js";
import { useStudioLaunchOnce } from "../../hooks/useStudioLaunchOnce.js";
import { RefModField } from "../../components/RefModField.jsx";
import { StudioSettingsTabs } from "../../components/StudioSettingsTabs.jsx";
import { RefModGuideLink } from "../../components/RefModGuide.jsx";
import { terminalStatuses } from "../../jobTypes.js";
import { RefModBatchItems } from "./RefModBatchItems.jsx";
import { RefModBatchDatasets, RefModSources } from "./RefModSources.jsx";
import { REFMOD_HELP_TARGETS } from "./refModHelpTargets.js";
import { trainingStudioHelp } from "./trainingStudio.help.js";
import { useHelpSubView, useRestoredSubView } from "../../help/useHelpSubView.js";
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

// Field help, consistent with docs/refmods.md ("Creating a RefMod"); each group's Guide link
// opens that guide at the matching section, and each (i) links its own section (`more`).
const HELP_TEXT = {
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
const HELP = Object.fromEntries(Object.entries(HELP_TEXT).map(([key, text]) => [key, { text, more: REFMOD_HELP_TARGETS[key] }]));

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
      <p className="refmod-note" aria-label="RefMod encoder">
        Encodes with the VAE installed by {chosen.name}. No other model is needed.{" "}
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
    <RefModField help={help?.text} helpTarget={help?.more} label={label}>
      <input
        max={bounds?.max}
        min={bounds?.min}
        onChange={(event) => update(field, event.target.value)}
        step={step ?? bounds?.step ?? 1}
        type="number"
        value={draft[field]}
      />
    </RefModField>
  );
}

function SelectField({ label, help, value, onChange, options }) {
  return (
    <RefModField help={help?.text} helpTarget={help?.more} label={label}>
      <select onChange={(event) => onChange(event.target.value)} value={value}>
        {options.map(([id, text]) => (
          <option key={id} value={id}>{text}</option>
        ))}
      </select>
    </RefModField>
  );
}

// The recipe fields each settings tab holds, for its "changed" dot: they differ from the selected preset.
const TAB_FIELDS = {
  method: [
    "mode", "shortEdge", "maxTokens", "multiplier", "canvasKind", "canvasWidth", "canvasHeight", "crop", "poolH", "poolW",
    "refineSteps", "refineLr",
  ],
  frames: ["latentFrames", "frameSnap", "dedupThreshold"],
  mask: ["backgroundRetention"],
};
const differs = (fields, a, b) => fields.some((field) => String(a[field]) !== String(b[field]));

const MASK_LABELS = {
  none: "No mask",
  broadcast: "One mask for every source",
  perSource: "One mask per source (in order)",
  datasetSubjectMasks: "Each dataset item's subject mask",
};

// What the engine plans to write, next to the budget it is written against.
function PlanFacts({ plan, exact }) {
  const [, frames, height, width] = plan.latentShape ?? [];
  const budget = Number(plan.recipe?.maxTokens) === 0 ? 0 : Number(plan.tokenBudget);
  const tokens = Number(plan.estimatedTokens);
  return (
    <>
      <strong className="refmod-plan-tokens">≈ {tokens.toLocaleString()} tokens</strong>
      {exact ? null : <span className="refmod-meta"> (upper bound)</span>}
      {budget ? (
        <span aria-hidden="true" className="refmod-plan-meter">
          <span style={{ width: `${Math.min(100, (tokens / budget) * 100)}%` }} />
        </span>
      ) : null}
      <span className="refmod-plan-facts">
        <span>Budget {budget ? budget.toLocaleString() : "off"}</span>
        <span>
          {frames} latent frame{frames === 1 ? "" : "s"} at {height}×{width}
        </span>
        <span>{Number(plan.tokensPerFrame).toLocaleString()} tokens per frame</span>
      </span>
    </>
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
    openRefModLibrary,
    studioLaunch,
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
  const [settingsTab, setSettingsTab] = useState(null);
  const formRef = useRef(null);
  const [preview, setPreview] = useState(null);
  const [previewError, setPreviewError] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [submitError, setSubmitError] = useState("");
  const [submitMessage, setSubmitMessage] = useState("");
  // The RefMod the last Create queued, so this page can offer it once it is saved.
  const [queuedRefModId, setQueuedRefModId] = useState("");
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
  // Back from Help returns to this mode (single or batch) (E4).
  const restoredMode = useRestoredSubView(trainingStudioHelp, "refmod");
  const [mode, setMode] = useState(restoredMode ?? "single");
  useHelpSubView(trainingStudioHelp, { refmod: mode });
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
  const { refMods, reload } = useRefModCatalog({ token, refreshKey, projectId });
  const createdRefMod = refMods.find((refMod) => refMod.id === queuedRefModId);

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
  function chooseBatchItems(datasetId, itemIds) {
    setBatchItems((current) => current.map((item) => (item.datasetId === datasetId ? { ...item, itemIds } : item)));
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
  function chooseInputItems(index, itemIds) {
    setInputs((current) => current.map((input, at) => (at === index ? { ...input, itemIds } : input)));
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
    const proceed = await appConfirm({
      title: "Delete preset?",
      message: `Delete preset “${selected.name}”?`,
      confirmLabel: "Delete",
      tone: "danger",
    });
    if (!proceed) return;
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
  function reuseRecipe(refMod) {
    setDraft(draftFromRecipe({ ...refMod.recipe, name: "" }));
    if (refMod.load) setLoad({ ...defaultLoadOptions(), ...refMod.load });
    setSubmitError("");
    setSubmitMessage(`Loaded the recipe of “${refMod.name || refMod.id}”. Add sources to use it.`);
    formRef.current?.scrollIntoView?.({ behavior: "smooth", block: "start" });
  }
  // "Reuse recipe" on the Models page.
  useStudioLaunchOnce(
    studioLaunch,
    (launch) => launch.view === "Train" && Boolean(launch.recipeOf),
    (launch) => reuseRecipe(launch.recipeOf),
  );
  function chooseMode(next) {
    setMode(next);
    // A mask per source cannot apply across datasets.
    if (next === "batch") setMask((current) => (current.kind === "perSource" ? { ...current, kind: "none" } : current));
  }
  async function submit() {
    if (!ready || submitting) return;
    setSubmitting(true);
    setSubmitError("");
    setSubmitMessage("");
    try {
      const job = await createRefModJob(body);
      setSubmitMessage(`Queued “${draft.name.trim()}” — RefMod ${job?.payload?.refModId ?? ""}`.trim());
      setQueuedRefModId(job?.payload?.refModId ?? "");
    } catch (err) {
      setSubmitError(errorMessage(err, "Couldn't queue the RefMod."));
    } finally {
      setSubmitting(false);
    }
  }

  const method = recipeMethod(draft);
  const training = draft.mode === "training";
  const concept = concepts.find((item) => item.id === draft.conceptType);
  const selectedPreset = presets.find((item) => item.id === presetId);
  const ownPreset = Boolean(selectedPreset) && !selectedPreset.builtin;
  const plan = previewFresh ? preview.plan : null;
  const tagsWritten = writtenTags(plan, draft);

  // Each tab's dot: what it holds differs from the selected preset.
  const presetDraft = draftFromRecipe(selectedPreset?.recipe);
  const presetLoad = { ...defaultLoadOptions(), ...selectedPreset?.load };
  const changed = {
    method: differs(TAB_FIELDS.method, draft, presetDraft),
    frames: differs(TAB_FIELDS.frames, draft, presetDraft),
    mask: mask.kind !== "none" || differs(TAB_FIELDS.mask, draft, presetDraft),
    load: differs(Object.keys(presetLoad), load, presetLoad),
  };
  const recipeEdited =
    changed.method || changed.frames || changed.load || differs(TAB_FIELDS.mask, draft, presetDraft);
  const maskOptions = Object.entries(MASK_LABELS).filter(([kind]) => !(batching && kind === "perSource"));
  const numberField = (props) => <NumberField draft={draft} update={update} {...props} />;

  const settingsTabs = [
    {
      id: "preset",
      label: "Preset",
      summary: `${selectedPreset?.name ?? "Identity"}${recipeEdited ? " · edited" : ""}`,
      content: (
        <div className="refmod-tab" role="group" aria-label="RefMod presets">
          <div className="studio-grid">
            <SelectField
              help={HELP.preset}
              label="Creation preset"
              onChange={applyPreset}
              options={presets.map((preset) => [preset.id, preset.builtin ? `${preset.name} (built-in)` : preset.name])}
              value={presetId}
            />
            <RefModField label="Preset name">
              <input onChange={(event) => setPresetName(event.target.value)} placeholder="e.g. Walk cycle" type="text" value={presetName} />
            </RefModField>
          </div>
          <div className="refmod-actions">
            <button className="secondary-action" onClick={() => savePreset({ asNew: true })} type="button">Save as new preset</button>
            <button className="secondary-action" disabled={!ownPreset} onClick={() => savePreset({ asNew: false })} type="button">Update preset</button>
            <button className="secondary-action" disabled={!ownPreset || !presetName.trim()} onClick={renamePreset} type="button">Rename preset</button>
            <button className="secondary-action danger" disabled={!ownPreset} onClick={deletePreset} type="button">Delete preset</button>
            <button
              className="refmod-text-button"
              onClick={() => {
                setDraft((current) => identityPresetRecipe(current.name, current.description, current.tags));
                setPresetId("builtin_identity");
              }}
              type="button"
            >
              Reset to identity preset
            </button>
            <RefModGuideLink section="presets" />
          </div>
          {presetError ? <p className="inline-warning">{presetError}</p> : null}
          {presetMessage ? <p className="refmod-note" role="status">{presetMessage}</p> : null}
        </div>
      ),
    },
    {
      id: "method",
      label: "Method & size",
      summary: `${{ encode: "Encode", pooled: "Pooled", refined: "Refined" }[method]} · ${draft.shortEdge || "default"} px`,
      changed: changed.method,
      content: (
        <div className="refmod-tab" role="group" aria-label="RefMod method and size">
          <div className="studio-grid">
            <SelectField
              help={HELP.method}
              label="Method"
              onChange={(value) => setDraft((current) => withMethod(current, value))}
              options={REFMOD_METHODS}
              value={method}
            />
            {numberField({ bounds: bounds.shortEdge, field: "shortEdge", help: HELP.shortEdge, label: "Short edge (px)" })}
            {numberField({ bounds: bounds.maxTokens, field: "maxTokens", help: HELP.maxTokens, label: "Token budget" })}
            {numberField({ bounds: bounds.multiplier, field: "multiplier", help: HELP.multiplier, label: "Repetition" })}
            {training ? (
              <>
                {numberField({ bounds: bounds.pool, field: "poolH", help: HELP.pool, label: "Pool height" })}
                {numberField({ bounds: bounds.pool, field: "poolW", help: HELP.pool, label: "Pool width" })}
                {numberField({ bounds: bounds.refineSteps, field: "refineSteps", help: HELP.refineSteps, label: "Refinement steps" })}
                {numberField({
                  bounds: { min: 0.0001, max: bounds.refineLr.max }, field: "refineLr", help: HELP.refineLr, label: "Refinement learning rate", step: 0.001,
                })}
              </>
            ) : (
              <>
                <SelectField
                  help={HELP.canvas}
                  label="Canvas"
                  onChange={(value) => update("canvasKind", value)}
                  options={[["firstSource", "First source's size"], ["fixed", "Fixed size"]]}
                  value={draft.canvasKind}
                />
                {draft.canvasKind === "fixed" ? (
                  <>
                    {numberField({ bounds: bounds.canvas, field: "canvasWidth", label: "Canvas width" })}
                    {numberField({ bounds: bounds.canvas, field: "canvasHeight", label: "Canvas height" })}
                  </>
                ) : null}
                <SelectField help={HELP.crop} label="Fit" onChange={(value) => update("crop", value)} options={REFMOD_CROPS} value={draft.crop} />
              </>
            )}
          </div>
          <div className="refmod-actions">
            <RefModGuideLink section="method-encode-pooled-or-refined" />
            <RefModGuideLink section="choosing-a-method-extraction-tradeoffs">Tradeoffs</RefModGuideLink>
          </div>
        </div>
      ),
    },
    {
      id: "frames",
      label: "Video frames",
      summary: `${draft.latentFrames || "default"} frames · ${{ causal4k1: "4k+1", none: "no snap", clip17k5: "17k+5" }[draft.frameSnap] ?? draft.frameSnap}`,
      changed: changed.frames,
      content: (
        <div className="studio-grid" role="group" aria-label="RefMod video frames">
          {numberField({ bounds: bounds.latentFrames, field: "latentFrames", help: HELP.latentFrames, label: "Latent frames per video" })}
          <SelectField
            help={HELP.frameSnap}
            label="Frame snap"
            onChange={(value) => update("frameSnap", value)}
            options={REFMOD_FRAME_SNAPS}
            value={draft.frameSnap}
          />
          {numberField({
            bounds: bounds.dedupThreshold, field: "dedupThreshold", help: HELP.dedupThreshold, label: "Near-duplicate threshold", step: 0.01,
          })}
        </div>
      ),
    },
    {
      id: "mask",
      label: "Mask",
      summary: MASK_LABELS[mask.kind],
      changed: changed.mask,
      content: (
        <div className="refmod-tab" role="group" aria-label="RefMod mask">
          <div className="studio-grid">
            <SelectField
              help={HELP.mask}
              label="Mask"
              onChange={(kind) => setMask((current) => ({ ...current, kind }))}
              options={maskOptions}
              value={mask.kind}
            />
            {numberField({
              bounds: bounds.backgroundRetention, field: "backgroundRetention", help: HELP.backgroundRetention,
              label: "Background retention (masked)", step: 0.05,
            })}
          </div>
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
          <div className="refmod-actions">
            <RefModGuideLink section="subject-masks" />
          </div>
        </div>
      ),
    },
    {
      id: "load",
      label: "Loading",
      summary: `${load.maxItems || "default"} files · ${load.maxFrames || "default"} frames`,
      changed: changed.load,
      content: (
        <div className="refmod-tab" role="group" aria-label="RefMod load caps">
          <div className="studio-grid">
            {[
              ["maxItems", "Folder max items", HELP.maxItems],
              ["maxFrames", "Max frames per video", HELP.maxFrames],
              ["maxEdge", "Max edge (px)", HELP.maxEdge],
            ].map(([field, label, help]) => (
              <NumberField bounds={bounds.load[field]} draft={load} field={field} help={help} key={field} label={label} update={updateLoad} />
            ))}
            <SelectField
              help={HELP.gifFrames}
              label="GIFs"
              onChange={(value) => updateLoad("gifFrames", value)}
              options={[["first", "First frame (a still)"], ["all", "Every frame (a video)"]]}
              value={load.gifFrames}
            />
          </div>
          <div className="refmod-actions">
            <RefModGuideLink section="loading-caps" />
          </div>
        </div>
      ),
    },
  ];

  return (
    <div className="refmod-studio" ref={formRef}>
      <WorkPanel
        actions={
          <div className="segmented-control compact-segment" role="group" aria-label="RefMod creation mode">
            {[["single", "One RefMod"], ["batch", "Batch from datasets"]].map(([id, label]) => (
              <button aria-pressed={mode === id} className={mode === id ? "active" : ""} key={id} onClick={() => chooseMode(id)} type="button">
                {label}
              </button>
            ))}
          </div>
        }
        eyebrow="Create a RefMod"
        hint={
          batching
            ? "One RefMod per training dataset, all made with the settings below."
            : "Save your references as one MiniMax-H3 reference you can reuse in Video Studio and Image Studio."
        }
      >
        <div className="refmod-form" aria-label="RefMod recipe">
          <div className="refmod-form-main">
            {batching ? (
              <RefModBatchDatasets
                datasets={datasets}
                items={batchItems}
                maxInputs={bounds.inputs.max}
                onChooseItems={chooseBatchItems}
                onRename={renameBatchItem}
                onToggle={toggleBatchDataset}
                preview={batchPreviewFresh ? batchPreview : null}
              />
            ) : (
              <RefModSources
                assets={assets}
                characters={characters}
                datasets={datasets}
                importAsset={importAsset}
                inputs={inputs}
                maxInputs={bounds.inputs.max}
                onAdd={addInputs}
                onChooseItems={chooseInputItems}
                onMove={move}
                onRemove={removeInput}
                preview={previewFresh ? preview : null}
                projectId={projectId}
              />
            )}
            <section aria-label="RefMod details" className="refmod-section">
              <div className="refmod-section-head">
                <h3>Details</h3>
              </div>
              <div className="refmod-fields">
                {batching ? null : (
                  <RefModField label="Name">
                    <input onChange={(event) => update("name", event.target.value)} placeholder="e.g. Ada portraits" type="text" value={draft.name} />
                  </RefModField>
                )}
                <SelectField
                  help={HELP.concept}
                  label="Concept"
                  onChange={(value) => update("conceptType", value)}
                  options={concepts.map((item) => [item.id, item.label])}
                  value={draft.conceptType}
                />
                <RefModField help={HELP.description.text} helpTarget={HELP.description.more} label="Description">
                  <input onChange={(event) => update("description", event.target.value)} type="text" value={draft.description} />
                </RefModField>
                <RefModField help={HELP.tags.text} helpTarget={HELP.tags.more} label="Tags">
                  <input onChange={(event) => update("tags", event.target.value)} placeholder="comma, separated" type="text" value={draft.tags} />
                </RefModField>
                {concept ? (
                  <p className="refmod-note refmod-fields-row" aria-label="Concept description">{concept.label}: {concept.description}</p>
                ) : null}
              </div>
            </section>
          </div>

          <aside aria-label="Plan and create" className="refmod-plan">
            <div className="refmod-section-head">
              <h3>Plan</h3>
              <RefModGuideLink section="the-preview" />
            </div>
            {batching ? (
              <section aria-label="RefMod batch preview" className="refmod-plan-result">
                <p className="refmod-note" role="status">
                  {batchPreviewFresh
                    ? `${batchPreview.planned} of ${batchPreview.items.length} datasets planned.`
                    : batchItems.length
                      ? draftError ? "Fix the settings to plan the batch." : batchPreviewErrorText || "Planning the batch…"
                      : "Select datasets to preview the batch."}
                </p>
                {batchRefusal ? <p className="inline-warning">{batchRefusal}</p> : null}
              </section>
            ) : (
              <section aria-label="RefMod preview" className="refmod-plan-result">
                <p aria-label="Expected token count" className={plan ? "refmod-plan-count" : "refmod-note"} role="status">
                  {plan ? (
                    <PlanFacts exact={preview.exact} plan={plan} />
                  ) : inputs.length ? (
                    draftError ? "Fix the settings to plan the RefMod." : previewError || "Planning the RefMod…"
                  ) : (
                    "Add sources to preview the RefMod."
                  )}
                </p>
                {plan ? (
                  <>
                    {[...(preview.maskWarnings ?? []), ...(plan.warnings ?? [])].map((warning) => (
                      <p className="inline-warning" key={warning}>{warning}</p>
                    ))}
                    {preview.framesEstimated ? (
                      <p className="refmod-note">Video frame counts are read from the container header; the saved RefMod records the exact count.</p>
                    ) : null}
                    {tagsWritten.length ? <p className="refmod-note">Tags written: {tagsWritten.join(" · ")}</p> : null}
                  </>
                ) : null}
              </section>
            )}
            {draftError ? <p className="inline-warning">{draftError}</p> : null}
            <EncoderSource encoder={encoder} onOpenModels={() => setActiveView("Models")} />
            <div className="refmod-create">
              <RefModField label="Save to">
                <select aria-label="Save RefMod to" onChange={(event) => setSaveScope(event.target.value)} value={saveScope}>
                  <option value="global">Global library (every project)</option>
                  <option value="project">This project only</option>
                </select>
              </RefModField>
              {batching ? (
                <button className="primary-action" disabled={!batchReady || submitting} onClick={submitBatch} type="button">
                  {submitting ? "Queuing…" : `Create ${batchItems.length} RefMod${batchItems.length === 1 ? "" : "s"}`}
                </button>
              ) : (
                <button className="primary-action" disabled={!ready || submitting} onClick={submit} type="button">
                  {submitting ? "Queuing…" : "Create RefMod"}
                </button>
              )}
              {!batching && plan && !draft.name.trim() ? <p className="refmod-note">Name the RefMod to create it.</p> : null}
              {submitError ? <p className="inline-warning">{submitError}</p> : null}
              {createdRefMod ? (
                <div className="refmod-created" role="status">
                  <p className="inline-success">“{createdRefMod.name || createdRefMod.id}” is ready.</p>
                  <div className="refmod-actions">
                    <button className="secondary-action" onClick={() => sendRefModToVideo(createdRefMod)} type="button">
                      Use in Video Studio
                    </button>
                    <button className="secondary-action" onClick={() => sendRefModToImage(createdRefMod)} type="button">
                      Use in Image Studio
                    </button>
                  </div>
                </div>
              ) : submitMessage ? (
                <p className="inline-success">{submitMessage}</p>
              ) : null}
              {openRefModLibrary ? (
                <button className="refmod-text-button" onClick={openRefModLibrary} type="button">
                  Saved RefMods are on the Models page
                </button>
              ) : null}
            </div>
          </aside>
        </div>
        <StudioSettingsTabs active={settingsTab} label="RefMod settings" onChange={setSettingsTab} tabs={settingsTabs} />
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
    </div>
  );
}
