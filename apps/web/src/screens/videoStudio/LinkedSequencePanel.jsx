import React, { useEffect, useState } from "react";
import { assetsApi } from "../../api/assetsResources.js";
import { assetUrl } from "../../components/assetMedia.jsx";
import { WorkerProgressCard } from "../../components/WorkerProgressCard.jsx";
import { errorMessage } from "../../errorMessage.js";
import { terminalStatuses } from "../../jobTypes.js";
import { ltxSavedContinuity, LTX23_AUDIO_RATE } from "../../ltxContinuity.js";
import { savedLinkedContinuity } from "../../linkedVideo.js";
import { linkedFrameDuration } from "./LinkedContinuityControls.jsx";

const assetName = (asset, fallback = "Saved take") => asset?.displayName ?? asset?.name ?? fallback;

export function LinkedSequencePanel({
  projectId, token, assets, jobs, selectedTipId, onSelectTip, featherMs, onChangeFeatherMs,
  onContinue, onUseRecipe, onPreview, onCancel, onOpenQueue,
}) {
  const [snapshot, setSnapshot] = useState(null);
  const [submitted, setSubmitted] = useState(null);
  const [publishing, setPublishing] = useState(false);
  const [openingRecipe, setOpeningRecipe] = useState(false);
  const [actionError, setActionError] = useState(null);
  const [refresh, setRefresh] = useState(0);
  const selectable = assets.filter((asset) => asset.type === "video" && !asset.status?.trashed && savedLinkedContinuity(asset));
  const tipId = selectedTipId || selectable[0]?.id;
  const tip = selectable.find((asset) => asset.id === tipId);
  const ltx = Boolean(ltxSavedContinuity(tip));
  const samplesPerMillisecond = ltx ? LTX23_AUDIO_RATE / 1000 : 32;
  const loadSequence = ltx ? assetsApi.ltxSequence : assetsApi.h3Sequence;
  const startExport = ltx ? assetsApi.exportLtxSequence : assetsApi.exportH3Sequence;
  const replacedId = savedLinkedContinuity(tip)?.replacesAssetId ??
    tip?.recipe?.normalizedSettings?.[ltx ? "ltxContinuity" : "h3Continuity"]?.replacesAssetId;
  const featherSamples = featherMs !== "" && Number.isInteger(Number(featherMs)) && Number(featherMs) >= 0 && Number(featherMs) <= 1000
    ? Number(featherMs) * samplesPerMillisecond
    : null;
  const requestKey = JSON.stringify([projectId, tipId, featherSamples, refresh]);
  const response = snapshot?.key === requestKey && snapshot.assets === assets ? snapshot : null;

  useEffect(() => {
    if (!tip || featherSamples == null) return;
    const controller = new AbortController();
    loadSequence(projectId, tipId, featherSamples, token, { signal: controller.signal }).then(
      (data) => { if (!controller.signal.aborted) setSnapshot({ key: requestKey, assets, data }); },
      (error) => {
        if (!controller.signal.aborted) setSnapshot({ key: requestKey, assets, error: errorMessage(error, "Could not load the saved sequence.") });
      },
    );
    return () => controller.abort();
    // Catalog changes can add descendants or remove a source on the selected path.
  }, [projectId, tip, tipId, token, featherSamples, requestKey, assets, loadSequence]);

  const { plan, descendantAssetIds = [] } = response?.data ?? {};
  const matchesRequest = (job) => job?.projectId === projectId &&
    job.payload?.[ltx ? "ltxSequenceTipAssetId" : "h3SequenceTipAssetId"] === tipId && job.payload?.audioFeatherSamples === featherSamples;
  // The POST response arrives before the job stream can supersede an earlier export.
  const justSubmitted = matchesRequest(submitted) && !jobs.some((job) => job.id === submitted.id) ? submitted : null;
  const lastExport = justSubmitted ?? jobs.find(matchesRequest);
  const output = lastExport?.status === "completed" ? lastExport.result : null;
  // The worker can report a path before the asset is published.
  const publishedAssetId = Array.isArray(output?.assetIds) ? output.assetIds[0] : null;
  const awaitingPublication = Boolean(output?.renderPath && !publishedAssetId);
  const exportInFlight = Boolean(lastExport && !terminalStatuses.has(lastExport.status)) || awaitingPublication;
  const renderedAsset = publishedAssetId ? assets.find((asset) => asset.id === publishedAssetId) : null;
  const downloadUrl = publishedAssetId && (renderedAsset?.file?.path || output.renderPath)
    ? assetUrl(renderedAsset?.file?.path ? renderedAsset : { projectId, file: { path: output.renderPath } })
    : null;

  async function exportSequence() {
    if (!plan || !tip || publishing || exportInFlight) return;
    setActionError(null);
    setPublishing(true);
    try {
      setSubmitted(await startExport(projectId, tip.id, featherSamples, token));
    } catch (error) {
      setActionError({ key: requestKey, message: errorMessage(error, "Could not queue this sequence export.") });
    } finally {
      setPublishing(false);
    }
  }

  async function openRecipe() {
    if (!tip || openingRecipe || !onUseRecipe) return;
    setActionError(null);
    setOpeningRecipe(true);
    try {
      const result = await onUseRecipe(tip, ltx ? { replaceLtxTake: true } : { replaceH3Take: true });
      if (!result?.ok) setActionError({ key: requestKey, message: "The saved recipe could not be opened. Try again after the catalog loads." });
    } catch (error) {
      setActionError({ key: requestKey, message: errorMessage(error, "Could not open the saved recipe.") });
    } finally {
      setOpeningRecipe(false);
    }
  }

  return (
    <section className="h3-sequence-panel" aria-label="Review linked takes">
      <div className="h3-sequence-fields">
        <label className="studio-field">
          Final take
          <select value={tipId ?? ""} onChange={(event) => onSelectTip(event.target.value)}>
            {tipId && !tip ? <option value={tipId} disabled>Saved take unavailable</option> : null}
            {!tipId ? <option value="">No saved takes</option> : null}
            {selectable.map((asset) => (
              <option key={asset.id} value={asset.id}>{assetName(asset, asset.id)}</option>
            ))}
          </select>
        </label>
        <label className="studio-field">
          Audio feather (ms)
          <input type="number" min={0} max={1000} step={1} value={featherMs}
            onChange={(event) => onChangeFeatherMs(event.target.value === "" ? "" : Number(event.target.value))} />
        </label>
      </div>
      {!tipId ? <p className="field-hint">Save continuity on a render to begin a sequence.</p> : null}
      {featherSamples == null ? <p role="alert">Choose an audio feather from 0 to 1000 ms.</p> : null}
      {tip && featherSamples != null && !response ? <p role="status">Reading the saved sequence…</p> : null}
      {response?.error ? (
        <p role="alert">
          {response.error}{" "}
          <button className="secondary-action" type="button" onClick={() => setRefresh((count) => count + 1)}>Retry preview</button>
        </p>
      ) : null}
      {tip ? (
        <div className="h3-sequence-actions">
          {onContinue ? <button className="secondary-action" type="button" onClick={() => onContinue(tip)}>Continue from this take</button> : null}
          {onUseRecipe ? <button className="secondary-action" disabled={openingRecipe} type="button" onClick={openRecipe}>
            {openingRecipe ? "Opening recipe…" : "Regenerate take as a branch"}
          </button> : null}
          {replacedId ? <button className="secondary-action" type="button" onClick={() => onSelectTip(replacedId)}>Review replaced take</button> : null}
        </div>
      ) : null}
      {descendantAssetIds.length > 0 ? (
        <details className="h3-continuity-details">
          <summary>{descendantAssetIds.length} {descendantAssetIds.length === 1 ? "take continues" : "takes continue"} from this branch</summary>
          <p className="field-hint">Regeneration creates a sibling take. These takes stay linked to the original branch.</p>
          <ul className="h3-sequence-descendants">
            {descendantAssetIds.map((id) => (
              <li key={id}><button type="button" className="secondary-action" onClick={() => onSelectTip(id)}>
                {assetName(selectable.find((asset) => asset.id === id), "Review descendant")}
              </button></li>
            ))}
          </ul>
        </details>
      ) : null}
      {plan ? (
        <>
          <p className="field-hint">{linkedFrameDuration(plan.frameCount, plan.fps)} · {plan.audioSampleCount.toLocaleString()} audio samples · {plan.width} × {plan.height}</p>
          <ol className="h3-sequence-takes">
            {plan.takes.map((take) => {
              const asset = selectable.find((item) => item.id === take.assetId);
              const [first, end] = take.videoFrames;
              const [audioStart, audioEnd] = take.audioSamples;
              const feather = take.audioFeather ? take.audioFeather[1] - take.audioFeather[0] : 0;
              return (
                <li key={take.assetId}>
                  <div>
                    <strong>{assetName(asset)}</strong>
                    <p className="field-hint">
                      {end > first ? `${linkedFrameDuration(end - first, plan.fps)} from frames ${first + 1}–${end}.` : "Picture replaced by a later take."}
                      {take.join?.dropPreviousFrames > 0 ? ` Redraws ${take.join.dropPreviousFrames} frames from the previous take.` : ""}
                      {audioEnd > audioStart
                        ? ` ${(audioEnd - audioStart).toLocaleString()} ${take.hasAudio ? "audio samples" : "silent samples"}.`
                        : " No audio retained."}
                      {feather > 0 ? ` ${(feather / samplesPerMillisecond).toFixed(1)} ms audio feather.` : ""}
                    </p>
                  </div>
                  <div className="h3-sequence-actions">
                    {asset ? <button className="secondary-action" type="button" onClick={() => onPreview(asset, [asset])}>Preview take</button> : null}
                    {take.assetId !== tipId ? (
                      <button className="secondary-action" type="button" onClick={() => onSelectTip(take.assetId)}>Review from here</button>
                    ) : null}
                  </div>
                </li>
              );
            })}
          </ol>
          <div className="h3-sequence-actions">
            <button className="prompt-cta" type="button" disabled={publishing || !tip || exportInFlight} onClick={exportSequence}>
              {publishing ? "Queueing export…" : "Export this path"}
            </button>
            {downloadUrl ? <a className="secondary-action" download href={downloadUrl}>Download sequence</a> : null}
            {renderedAsset ? <button className="secondary-action" type="button" onClick={() => onPreview(renderedAsset, [renderedAsset])}>Play export</button> : null}
          </div>
        </>
      ) : null}
      {actionError?.key === requestKey ? <p role="alert">{actionError.message}</p> : null}
      {awaitingPublication ? <p role="status">Saving the sequence…</p> : lastExport ? (
        <WorkerProgressCard job={lastExport} onCancel={onCancel} onOpenQueue={onOpenQueue} />
      ) : null}
    </section>
  );
}
