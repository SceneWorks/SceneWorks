import { useEffect, useMemo, useState } from "react";
import { isAbortError } from "../api.js";
import { captionHash, nextDismissedChecks, readinessBySelectionKey, readinessQueryParams, trainBlockedByReadiness } from "./datasetReadiness.js";

// Own the advisory quality and mask reports for the saved dataset.
export function useDatasetReadiness({
  activeProject, activeDataset, characters,
  associatedCharacterId, configDraft, selectedTarget,
  selectedPreset, jobs, loadTrainingDatasetReadiness,
  loadTrainingDatasetReadinessProgress, loadTrainingDatasetSubjectMasks, setTrainingDatasetItemQualityAck,
  setDatasetError,
}) {
  // Dataset Doctor readiness report (sc-6534), fetched server-side over the saved
  // dataset. `null` until the first fetch resolves; the loading flag keeps badges in
  // a neutral "not assessed" state rather than flashing green while a fetch is in flight.
  const [readiness, setReadiness] = useState(null);
  const [readinessLoading, setReadinessLoading] = useState(false);
  const [readinessProgress, setReadinessProgress] = useState(null);
  // Bumped after a per-image override write (sc-6534) to re-fetch readiness — an ack is a metadata
  // write that doesn't change the dataset version, so it isn't caught by the version-keyed effect.
  const [readinessRefreshTick, setReadinessRefreshTick] = useState(0);
  // Subject masks (sc-2126): the saved dataset's /subject-masks report (coverage + per-image status),
  // refetched on dataset version / mask-job completion, replaced by an upload's response.
  const [subjectMasks, setSubjectMasks] = useState(null);

  // Per-thumbnail readiness, keyed by the same selection id the caption grid renders
  // under (sc-6534). An absent entry means "not assessed yet" — never silently good.
  const readinessByKey = useMemo(() => readinessBySelectionKey(activeDataset, readiness), [activeDataset, readiness]);
  // Train is disabled only when a saved report exists and is genuinely Blocked (too few
  // images / a fatal flag). Bias to warn: no report or a warning gate never hard-blocks.
  const readinessBlocksTraining = trainBlockedByReadiness(readiness);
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

  return {
    readiness, readinessLoading, readinessProgress, readinessByKey, readinessBlocksTraining,
    subjectMasks, setSubjectMasks, toggleItemQualityAck,
  };
}
