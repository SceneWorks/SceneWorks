import { useCallback, useLayoutEffect, useRef } from "react";
import { isAbortError } from "../api.js";
import { isCurrentProjectRequest } from "../appStateHelpers.js";
import { refreshFailure, refreshSuccess } from "../refreshResult.js";

// Settles with "aborted" once `signal` aborts; never settles otherwise.
function abortedBy(signal) {
  return new Promise((resolve) => {
    if (signal.aborted) resolve(refreshFailure("aborted"));
    else signal.addEventListener("abort", () => resolve(refreshFailure("aborted")), { once: true });
  });
}

// One owner for project-list request admission, stale/abort suppression and results.
// Domain callbacks retain selection, loading, normalization and error presentation.
// The committed options ref keeps refresh stable without publishing abandoned renders.
//
// By default a list is latest-result: a refresh aborts the one in flight. With `coalesce`, a
// refresh asked for while a load of the same project is in flight lets that load finish and
// commit, then runs ONE follow-up load for every refresh asked for meanwhile. That is for a list
// whose load depends on what the previous load committed (the asset catalog's change cursor): if
// every newer refresh aborted the in-flight one, a read slower than the refresh cadence would
// never commit, and each refresh would start from scratch again.
export function useProjectScopedList(options) {
  const { token, activeProject, activeProjectRef, optionalProject = false, resident = true, scopeKey } = options;
  const optionsRef = useRef(options);
  const requestIdRef = useRef(0);
  const controllersRef = useRef(new Set());
  // Coalescing state: the load in flight and the follow-up queued behind it (`{ projectId,
  // promise }`), and an epoch that invalidates a queued follow-up when the list's owner changes.
  const inFlightRef = useRef(null);
  const followUpRef = useRef(null);
  const epochRef = useRef(0);
  const refreshRef = useRef(null);
  useLayoutEffect(() => { optionsRef.current = options; });
  useLayoutEffect(() => () => {
    requestIdRef.current += 1;
    epochRef.current += 1;
    inFlightRef.current = null;
    followUpRef.current = null;
    for (const controller of controllersRef.current) controller.abort();
    controllersRef.current.clear();
  }, [resident, activeProject?.id, token, scopeKey]);
  const refresh = useCallback(async (projectId = activeProject?.id, { signal } = {}) => {
    const current = () => !projectId && optionalProject ||
      isCurrentProjectRequest(activeProjectRef?.current?.id ?? null, projectId ?? null);
    const config = optionsRef.current;
    if (config.resident === false) return refreshFailure("inactive");
    // Training mutations explicitly reload a named project through the live ref.
    // Render-owned lists admit from this render before passive refs catch up.
    const admissionProjectId = config.admitFromRef ? activeProjectRef?.current?.id : activeProject?.id;
    if (projectId && !isCurrentProjectRequest(admissionProjectId ?? null, projectId)) {
      return refreshFailure("stale");
    }
    if (config.admitFromRef && !current()) return refreshFailure("stale");
    const inFlight = inFlightRef.current;
    if (config.coalesce && inFlight && inFlight.projectId === (projectId ?? null)) {
      let followUp = followUpRef.current;
      if (followUp?.projectId !== inFlight.projectId) {
        const epoch = epochRef.current;
        const queued = { projectId: inFlight.projectId, promise: null };
        // Starts only after the in-flight load has settled (and committed, if it succeeded), so
        // it continues from what that load left. Nobody's signal stops it: it serves every
        // refresh asked for meanwhile, and an owner change drops it through the epoch.
        queued.promise = inFlight.promise.then(() => undefined, () => undefined).then(() => {
          if (followUpRef.current === queued) followUpRef.current = null;
          if (epochRef.current !== epoch) return refreshFailure("stale");
          return refreshRef.current(projectId);
        });
        followUpRef.current = queued;
        followUp = queued;
      }
      return signal ? Promise.race([followUp.promise, abortedBy(signal)]) : followUp.promise;
    }
    const requestId = ++requestIdRef.current;
    const ownsRequest = () => optionsRef.current.resident !== false && current() && requestIdRef.current === requestId;
    if (!projectId && !optionalProject) {
      config.onMissing?.();
      return refreshFailure("missing-project");
    }
    // Progress can request another refresh before the previous fetch settles.
    // This is a latest-result list: abort superseded work instead of retaining
    // one in-flight response per completed image during a long batch. (A coalescing
    // list only gets here with nothing of this project in flight.)
    for (const previous of controllersRef.current) previous.abort();
    controllersRef.current.clear();
    const controller = new AbortController();
    const abort = () => controller.abort();
    signal?.addEventListener("abort", abort, { once: true });
    if (signal?.aborted) controller.abort();
    controllersRef.current.add(controller);
    const context = config.onStart?.(projectId ?? null);
    const run = (async () => {
      try {
        const items = await config.load(projectId, token, { signal: controller.signal });
        if (!ownsRequest()) return refreshFailure("stale");
        if (controller.signal.aborted) return refreshFailure("aborted");
        config.setItems?.(config.normalize ? config.normalize(items) : items);
        config.onSuccess?.(items, projectId ?? null);
        config.setError?.("");
        return refreshSuccess(items);
      } catch (error) {
        if (!ownsRequest()) return refreshFailure("stale", error);
        if (isAbortError(error) || controller.signal.aborted) return refreshFailure("aborted", error);
        config.onError?.(error, projectId ?? null);
        config.setError?.(error.message);
        return refreshFailure("error", error);
      } finally {
        controllersRef.current.delete(controller);
        signal?.removeEventListener("abort", abort);
        config.onSettled?.({ projectId, context, ownsRequest: ownsRequest(), aborted: controller.signal.aborted });
      }
    })();
    // A follow-up chains on `entry.promise`, so it starts only once this entry has left
    // `inFlightRef` and cannot coalesce behind its own predecessor.
    const entry = { projectId: projectId ?? null, promise: null };
    entry.promise = run.finally(() => {
      if (inFlightRef.current === entry) inFlightRef.current = null;
    });
    inFlightRef.current = entry;
    return entry.promise;
  }, [activeProject, activeProjectRef, optionalProject, token]);
  useLayoutEffect(() => { refreshRef.current = refresh; });
  return refresh;
}
