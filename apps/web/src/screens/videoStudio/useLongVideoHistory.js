import { useEffect, useMemo, useState } from "react";
import { projectsApi } from "../../api/projectsResources.js";
import { mergeFreshJobs } from "../../appHelpers.js";
import { errorMessage } from "../../errorMessage.js";
import { terminalStatuses } from "../../jobTypes.js";

const EMPTY_JOBS = [];
// These pages are explicitly loaded through the project's history API, independently of the Queue.
const historyMergeOptions = { maxTerminalJobs: Infinity };

export function useLongVideoHistory(projectId, token, queueJobs) {
  const [history, setHistory] = useState(null);
  const [refresh, setRefresh] = useState(0);
  const [olderRequest, setOlderRequest] = useState(null);
  const live = useMemo(() => queueJobs.filter((job) => job.projectId === projectId && job.payload?.advanced?.videoWindows), [projectId, queueJobs]);
  const liveHistoryKey = live.map(({ id, status }) => `${id}:${terminalStatuses.has(status)}`).join(",");
  const current = history?.projectId === projectId ? history : null;
  const before = olderRequest && olderRequest.projectId === projectId ? olderRequest.cursor : null;

  useEffect(() => {
    if (!projectId) return;
    const controller = new AbortController();
    projectsApi.longVideoHistory(projectId, token, { signal: controller.signal }).then(
      (page) => {
        if (controller.signal.aborted) return;
        setHistory((previous) => {
          const prior = previous?.projectId === projectId ? previous : null;
          return {
            projectId,
            jobs: mergeFreshJobs(prior?.jobs ?? EMPTY_JOBS, page?.jobs ?? EMPTY_JOBS, historyMergeOptions),
            nextBefore: prior?.loadedOlder ? prior.nextBefore : page?.nextBefore ?? null,
            loadedOlder: prior?.loadedOlder ?? false,
            error: "",
          };
        });
      },
      (error) => {
        if (controller.signal.aborted) return;
        setHistory((previous) => ({
          ...(previous?.projectId === projectId ? previous : { projectId, jobs: EMPTY_JOBS }),
          error: errorMessage(error, "Could not load saved continuous video attempts."),
        }));
      },
    );
    return () => controller.abort();
  }, [projectId, token, liveHistoryKey, refresh]);

  useEffect(() => {
    if (!projectId || !before) return;
    const controller = new AbortController();
    projectsApi.longVideoHistory(projectId, token, { before, signal: controller.signal }).then(
      (page) => {
        if (controller.signal.aborted) return;
        setHistory((previous) => ({
          projectId,
          jobs: mergeFreshJobs(previous?.projectId === projectId ? previous.jobs : EMPTY_JOBS, page?.jobs ?? EMPTY_JOBS, historyMergeOptions),
          nextBefore: page?.nextBefore ?? null,
          loadedOlder: true,
          error: "",
        }));
        setOlderRequest(null);
      },
      (error) => {
        if (controller.signal.aborted) return;
        setHistory((previous) => ({
          ...(previous?.projectId === projectId ? previous : { projectId, jobs: EMPTY_JOBS }),
          error: errorMessage(error, "Could not load older continuous video attempts."),
        }));
        setOlderRequest(null);
      },
    );
    return () => controller.abort();
  }, [projectId, token, before]);

  const jobs = useMemo(() => mergeFreshJobs(live, current?.jobs ?? EMPTY_JOBS, historyMergeOptions), [live, current]);
  return {
    jobs,
    loading: Boolean(projectId && !current),
    error: current?.error,
    loadingOlder: Boolean(before),
    loadOlder: current?.nextBefore ? () => setOlderRequest({ projectId, cursor: current.nextBefore }) : null,
    retryHistory: () => setRefresh((number) => number + 1),
  };
}
