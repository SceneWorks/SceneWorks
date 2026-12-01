import React, { useEffect, useMemo, useState } from "react";
import { useAppContext } from "../../context/AppContext.js";
import { refModsApi } from "../../api/refModsResources.js";
import { isAbortError } from "../../api.js";
import { errorMessage } from "../../errorMessage.js";
import { ImageEditSourcePickerField } from "../../components/AssetPicker.jsx";
import { WorkPanel } from "../../components/WorkPanel.jsx";
import { WorkerProgressCard } from "../../components/WorkerProgressCard.jsx";
import { useRefModCatalog } from "../../hooks/useRefModCatalog.js";
import { terminalStatuses } from "../../jobTypes.js";
import {
  REFMOD_CONCEPT_TYPES,
  REFMOD_MAX_SOURCE_IMAGES,
  REFMOD_MAX_TOKENS,
  REFMOD_SHORT_EDGE,
  completedRefModJobsKey,
  describeTokenPreview,
  identityPresetRecipe,
  isRefModJob,
  recipeDraftError,
  recipeForApi,
} from "../../refMods.js";

const PREVIEW_DEBOUNCE_MS = 300;

// Training Studio → RefMod (SW-6056): build a MiniMax-H3 RefMod — a saved reference latent — from
// ordered project images. The recipe starts at the editable identity preset; the expected token
// count is computed by the API from image geometry alone (nothing is encoded until the job runs).
// Creation is an ordinary `ref_mod_create` job (progress, cancel, retry, restart recovery), and the
// saved RefMods live in their own catalog with a "Use in Video Studio" action.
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
    sendRefModToVideo,
    setPreviewAsset,
  } = useAppContext();
  const projectId = activeProject?.id;
  const imageAssets = useMemo(
    () => assets.filter((asset) => asset.type === "image" || asset.type === "frame"),
    [assets],
  );
  const [sourceAssetIds, setSourceAssetIds] = useState([]);
  const [draft, setDraft] = useState(() => identityPresetRecipe());
  const [preview, setPreview] = useState(null);
  const [previewError, setPreviewError] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [submitError, setSubmitError] = useState("");
  const [submitMessage, setSubmitMessage] = useState("");

  // A different workspace owns different images: drop a selection that cannot belong to it.
  useEffect(() => {
    setSourceAssetIds([]);
    setPreview(null);
  }, [projectId]);

  const draftError = recipeDraftError(draft);
  const shortEdge = draft.shortEdge;
  const maxTokens = draft.maxTokens;
  useEffect(() => {
    if (!projectId || !sourceAssetIds.length || draftError) {
      setPreview(null);
      setPreviewError("");
      return undefined;
    }
    const controller = new AbortController();
    const timer = setTimeout(() => {
      refModsApi
        .preview(projectId, token, {
          method: "POST",
          body: JSON.stringify({
            sourceAssetIds,
            recipe: { shortEdge: Number(shortEdge), maxTokens: Number(maxTokens) },
          }),
          signal: controller.signal,
        })
        .then((result) => {
          setPreview(result);
          setPreviewError("");
        })
        .catch((err) => {
          if (isAbortError(err)) return;
          setPreview(null);
          setPreviewError(errorMessage(err, "Couldn't compute the token preview."));
        });
    }, PREVIEW_DEBOUNCE_MS);
    return () => {
      clearTimeout(timer);
      controller.abort();
    };
  }, [projectId, token, sourceAssetIds, shortEdge, maxTokens, draftError]);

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
      (job.status !== "completed" || job.result?.refModRegistered === false),
  );
  const refreshKey = completedRefModJobsKey(jobs);
  const { refMods, status: catalogStatus, error: catalogError, reload } = useRefModCatalog({ token, refreshKey });
  const [deleting, setDeleting] = useState(new Set());

  const ready = Boolean(projectId) && sourceAssetIds.length > 0 && draft.name.trim() && !draftError;

  function update(field, value) {
    setDraft((current) => ({ ...current, [field]: value }));
  }
  function move(index, delta) {
    setSourceAssetIds((current) => {
      const next = [...current];
      const target = index + delta;
      if (target < 0 || target >= next.length) return current;
      [next[index], next[target]] = [next[target], next[index]];
      return next;
    });
  }
  async function submit() {
    if (!ready || submitting) return;
    setSubmitting(true);
    setSubmitError("");
    setSubmitMessage("");
    try {
      const job = await createRefModJob({ sourceAssetIds, recipe: recipeForApi(draft) });
      setSubmitMessage(`Queued “${draft.name.trim()}” — RefMod ${job?.payload?.refModId ?? ""}`.trim());
    } catch (err) {
      setSubmitError(errorMessage(err, "Couldn't queue the RefMod."));
    } finally {
      setSubmitting(false);
    }
  }
  async function remove(refMod) {
    if (!window.confirm(`Delete RefMod “${refMod.name || refMod.id}”? Its saved file is removed.`)) return;
    setDeleting((current) => new Set(current).add(refMod.id));
    try {
      await refModsApi.item(refMod.id, token, { method: "DELETE" });
      reload();
    } catch (err) {
      setSubmitError(errorMessage(err, "Couldn't delete the RefMod."));
    } finally {
      setDeleting((current) => {
        const next = new Set(current);
        next.delete(refMod.id);
        return next;
      });
    }
  }

  const assetsById = useMemo(() => new Map(imageAssets.map((asset) => [asset.id, asset])), [imageAssets]);

  return (
    <div className="refmod-studio">
      <WorkPanel
        className="training-config-panel"
        eyebrow="Create a RefMod"
        hint="A RefMod saves your images as a MiniMax-H3 reference you can reuse in Video Studio (MiniMax-H3 References → Reference to Video). Pick the images in order, adjust the recipe, then queue it."
      >
        <div className="training-config-form" aria-label="RefMod recipe">
          <ImageEditSourcePickerField
            assets={imageAssets}
            buttonLabel="Select images"
            characters={characters}
            changeLabel="Edit images"
            clearable
            emptyLabel="No images selected"
            eyebrow="Training Studio"
            importAsset={importAsset}
            label={`Source images (in order, up to ${REFMOD_MAX_SOURCE_IMAGES})`}
            multiple
            onChange={(ids) => setSourceAssetIds(Array.isArray(ids) ? ids : [])}
            projectId={projectId}
            values={sourceAssetIds}
          />
          {sourceAssetIds.length > 1 ? (
            <ol className="refmod-source-order" aria-label="Source image order">
              {sourceAssetIds.map((id, index) => (
                <li key={id}>
                  <span>{assetsById.get(id)?.displayName ?? id}</span>
                  <button className="secondary-action" disabled={index === 0} onClick={() => move(index, -1)} type="button"
                    aria-label={`Move ${assetsById.get(id)?.displayName ?? id} earlier`}>↑</button>
                  <button className="secondary-action" disabled={index === sourceAssetIds.length - 1} onClick={() => move(index, 1)} type="button"
                    aria-label={`Move ${assetsById.get(id)?.displayName ?? id} later`}>↓</button>
                </li>
              ))}
            </ol>
          ) : null}
          <div className="training-config-grid">
            <label>
              Name
              <input onChange={(event) => update("name", event.target.value)} placeholder="e.g. Ada portraits" value={draft.name} />
            </label>
            <label>
              Concept
              <select onChange={(event) => update("conceptType", event.target.value)} value={draft.conceptType}>
                {REFMOD_CONCEPT_TYPES.map(([value, label]) => (
                  <option key={value} value={value}>{label}</option>
                ))}
              </select>
            </label>
            <label>
              Short edge (px)
              <input max={REFMOD_SHORT_EDGE.max} min={REFMOD_SHORT_EDGE.min} onChange={(event) => update("shortEdge", event.target.value)}
                step={REFMOD_SHORT_EDGE.step} type="number" value={draft.shortEdge} />
            </label>
            <label>
              Token budget
              <input max={REFMOD_MAX_TOKENS.max} min={REFMOD_MAX_TOKENS.min} onChange={(event) => update("maxTokens", event.target.value)}
                step={REFMOD_MAX_TOKENS.step} type="number" value={draft.maxTokens} />
            </label>
            <label>
              Tags
              <input onChange={(event) => update("tags", event.target.value)} placeholder="comma, separated" value={draft.tags} />
            </label>
            <label>
              Description
              <input onChange={(event) => update("description", event.target.value)} value={draft.description} />
            </label>
          </div>
          <p className="training-field-hint">
            Mode: encode (each image becomes one latent frame; images are only ever downscaled).{" "}
            <button className="link-button" onClick={() => setDraft((current) => identityPresetRecipe(current.name, current.description, current.tags))} type="button">
              Reset to identity preset
            </button>
          </p>
          {draftError ? <p className="inline-warning">{draftError}</p> : null}
          <p className="training-field-hint" aria-label="Expected token count" role="status">
            {preview
              ? describeTokenPreview(preview)
              : sourceAssetIds.length
                ? previewError || "Computing the expected token count…"
                : "Select images to see the expected token count."}
          </p>
          {preview?.budgetApplied ? (
            <p className="training-field-hint">The budget keeps evenly spaced frames; near-duplicate images can lower the count further.</p>
          ) : null}
          {preview?.singleFrameOverBudget ? (
            <p className="inline-warning">One frame alone exceeds the token budget; raise the budget or lower the short edge.</p>
          ) : null}
          {submitError ? <p className="inline-warning">{submitError}</p> : null}
          {submitMessage ? <p className="inline-success">{submitMessage}</p> : null}
          <div className="training-run-actions">
            <button className="primary-action" disabled={!ready || submitting} onClick={submit} type="button">
              {submitting ? "Queuing…" : "Create RefMod"}
            </button>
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
                  job.result?.refModRegistered === false ? (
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

      <WorkPanel className="training-config-panel" eyebrow="Saved RefMods" hint="RefMods have their own catalog, separate from LoRAs.">
        {catalogStatus === "error" ? <p className="inline-warning">{catalogError}</p> : null}
        {catalogStatus === "loading" ? <p className="muted">Loading saved RefMods…</p> : null}
        {catalogStatus === "ready" && !refMods.length ? <p className="muted">No RefMods yet.</p> : null}
        {refMods.length ? (
          <ul className="refmod-catalog" aria-label="Saved RefMods">
            {refMods.map((refMod) => (
              <li key={refMod.id} className="refmod-catalog-item">
                <div>
                  <strong>{refMod.name || refMod.id}</strong>
                  <span className="muted">
                    {" "}
                    {[refMod.conceptType, refMod.kind, Number.isFinite(refMod.tokenCount) ? `${refMod.tokenCount.toLocaleString()} tokens` : null]
                      .filter(Boolean)
                      .join(" · ")}
                  </span>
                  {refMod.description ? <p className="training-field-hint">{refMod.description}</p> : null}
                  {refMod.installState !== "installed" ? <p className="inline-warning">The saved file is missing.</p> : null}
                </div>
                <div className="training-run-actions">
                  <button className="primary-action" disabled={refMod.installState !== "installed" || !sendRefModToVideo}
                    onClick={() => sendRefModToVideo?.(refMod)} type="button">Use in Video Studio</button>
                  <button className="secondary-action danger" disabled={deleting.has(refMod.id)} onClick={() => remove(refMod)} type="button">
                    {deleting.has(refMod.id) ? "Deleting…" : "Delete"}
                  </button>
                </div>
              </li>
            ))}
          </ul>
        ) : null}
      </WorkPanel>
    </div>
  );
}
