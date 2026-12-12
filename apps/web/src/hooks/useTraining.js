import { useAppDomainValue } from "../context/useAppDomainValue.js";
import { useProjectScopedList } from "./useProjectScopedList.js";
import { trainingApi } from "../api/trainingResources.js";
import { useResidentState } from "./useResidentState.js";
import { useCallback, useMemo } from "react";
import { isCurrentProjectRequest } from "../appStateHelpers.js";
import { trackedLazyImport } from "../components/LazyScreen.jsx";
import { trackLazyWork } from "../lazyWork.js";

// The dataset and training-job actions (trainingActions.js) load on the first one.
let actionsImport = null;

function importTrainingActions() {
  actionsImport ??= trackedLazyImport(() => import("./trainingActions.js")).catch((error) => {
    // A failed chunk load is retried by the next action rather than remembered.
    actionsImport = null;
    throw error;
  });
  return actionsImport;
}

const ACTIONS = [
  "loadTrainingDataset",
  "loadTrainingDatasetReadiness",
  "loadTrainingDatasetReadinessProgress",
  "setTrainingDatasetItemQualityAck",
  "createTrainingDataset",
  "uploadTrainingDatasetItem",
  "uploadLtxPreparedBundle",
  "removeLtxPreparedBundle",
  "updateTrainingDataset",
  "appendTrainingDatasetItems",
  "batchRenameTrainingDataset",
  "moveTrainingDataset",
  "deleteTrainingDataset",
  "writeTrainingDatasetCaptionSidecars",
  "createTrainingDatasetCaptionJob",
  "createTrainingDatasetParquetImportJob",
  "createTrainingDatasetUpscaleJob",
  "createTrainingDatasetAnalysisJob",
  "createTrainingDatasetFaceAnalysisJob",
  "createTrainingDatasetSubjectMaskJob",
  "loadTrainingDatasetSubjectMasks",
  "uploadTrainingDatasetSubjectMask",
  "removeTrainingDatasetSubjectMask",
  "smartCropTrainingDataset",
  "stripExifTrainingDataset",
  "createTrainingJob",
];

// Owns the project's training-dataset state plus dataset CRUD, caption sidecar/job,
// and training-job creation. Extracted from App.jsx (sc-1651). The training target/
// preset catalogs stay in App (bulk-loaded by refreshData) — only the project-scoped
// dataset workflow lives here. Shared concerns (token, activeProject, error, jobs) are
// passed in; caption/training jobs push onto the shared jobs list via setJobs.
//
// sc-4194: the actions keep a stable identity across App's SSE-driven re-renders, letting
// appContextValue memoize. Each resolves or rejects as its trainingActions.js function does; a
// chunk that fails to load rejects it like a failed request.
export function useTraining({ token, activeProject, activeProjectRef, setError, setJobs, resident = true }) {
  const [trainingDatasets, setTrainingDatasets] = useResidentState([], resident);
  const [trainingDatasetsProjectId, setTrainingDatasetsProjectId] = useResidentState(null, resident);
  const [loadingTrainingDatasets, setLoadingTrainingDatasets] = useResidentState(false, resident);
  const [trainingDatasetsError, setTrainingDatasetsError] = useResidentState("", resident);
  const isCurrentTrainingRequest = useCallback(
    (projectId) =>
      isCurrentProjectRequest(activeProjectRef?.current?.id ?? null, projectId),
    [activeProjectRef],
  );

  const refreshTrainingDatasets = useProjectScopedList({
    token, activeProject, activeProjectRef, resident,
    load: trainingApi.datasets,
    admitFromRef: true,
    setItems: setTrainingDatasets,
    onMissing: () => {
      setTrainingDatasets([]);
      setTrainingDatasetsProjectId(null);
      setTrainingDatasetsError("");
      setLoadingTrainingDatasets(false);
    },
    onStart: () => setLoadingTrainingDatasets(true),
    onSuccess: (_items, projectId) => {
      setTrainingDatasetsProjectId(projectId);
      setTrainingDatasetsError("");
    },
    onError: (error, projectId) => {
      setTrainingDatasets([]);
      setTrainingDatasetsProjectId(projectId);
      setTrainingDatasetsError(error.message);
    },
    onSettled: ({ ownsRequest, aborted }) => {
      if (ownsRequest && !aborted) setLoadingTrainingDatasets(false);
    },
  });

  const actions = useMemo(() => {
    const deps = { token, activeProject, isCurrentTrainingRequest, refreshTrainingDatasets, setJobs, setError };
    return Object.fromEntries(ACTIONS.map((name) => [
      name,
      (...args) => trackLazyWork(`trainingActions.${name}`, importTrainingActions().then((loaded) => loaded[name](deps, ...args))),
    ]));
  }, [token, activeProject, isCurrentTrainingRequest, refreshTrainingDatasets, setJobs, setError]);

  const context = useAppDomainValue({
    trainingDatasets,
    trainingDatasetsProjectId,
    loadingTrainingDatasets,
    trainingDatasetsError,
    refreshTrainingDatasets,
    ...actions,
  });
  return { ...context, setTrainingDatasets, setTrainingDatasetsProjectId, setTrainingDatasetsError, context };
}
