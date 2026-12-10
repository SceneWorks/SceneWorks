import { loadQueueAssets, queueAssetRequestKey } from "../queueAssets.js";
import { mergeAssetChanges, normalizeAssetChanges } from "../assetCatalog.js";
import { useAppDomainValue } from "../context/useAppDomainValue.js";
import { useProjectScopedList } from "../hooks/useProjectScopedList.js";
import { systemApi } from "../api/systemResources.js";
import { trainingApi } from "../api/trainingResources.js";
import { assetsApi } from "../api/assetsResources.js";
import { projectsApi } from "../api/projectsResources.js";
import { jobsApi } from "../api/jobsResources.js";
import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { isAbortError } from "../api.js";
import { beginAssetRequest, settleAssetRequest } from "../startupTiming.js";
import { sortWorkers } from "../sorters.js";
import { isDesktop as isDesktopShell } from "../runtime.js";
import { SIMPLE_MODE } from "../simple/uiMode.js";
import { mergeFreshJobs } from "../appHelpers.js";
import { applySuccessfulProjectRefresh, reconcileSelectedAssetId } from "../appStateHelpers.js";
import { assetCatalogScopeForRoute, hydrationDomainsForRoute, hydrationLedgerKey, PROJECT_HYDRATION_DOMAINS, isProjectHydrationDomain } from "../appHydration.js";
import { refreshFailure, refreshSuccess } from "../refreshResult.js";
import { isValidCapabilitiesPayload } from "../modelEligibility.js";

// F-189: extracted from App along its existing concern boundary.
export function useShellHydration({
  residentDomains, jobsRef, loadedAssets, ready, token, activeProject, setAssets, setLoadedAssetsProjectId, setAssetLoadState, setCharacters, setSavedVoices, setPersonTracks, setTimelines, setTimelinesProjectId, setPresets, setPromptBatches, setLoras, setTrainingDatasets, setTrainingDatasetsProjectId, setTrainingDatasetsError, setSelectedTimelineId, setActiveTimeline, setMacCapabilitiesAuthoritative, setMacCapabilitiesLoading, setMacCapabilities, setMacCapabilitiesError, setDomainError, setProjects, setActiveProject, setProjectsLoaded, setJobs, setQueueSummary, setWorkers, refreshModels, domainErrors, setTrainingTargets, setTrainingTargetsError, setTrainingPresets, setTrainingPresetsError, activeProjectRef, loadedAssetsProjectId, setSelectedAssetId, refreshLoras, setupCompleted, authenticated, uiMode, simpleActiveScreen, activeView, refreshCharacters, refreshSavedVoices, refreshPresets, refreshPromptBatches, refreshTrainingDatasets, refreshPersonTracks, refreshTimelines, projectsLoaded, activeAssetLoadState, hasLibraryConsumerAsset
}) {

  // A retry or token transition supersedes any older capabilities request. Fetch aborts normally
  // provide this guarantee too, but the request id keeps a late/non-cooperative response from
  // restoring stale platform facts after a newer request has started.
  const macCapabilitiesRequestRef = useRef(0);

  const hydrationLedgerRef = useRef(new Map());
  const launchHydrationsRef = useRef(new Set());
  const residentDomainsRef = useRef(residentDomains);
  const queueAssetsRoute = uiMode !== SIMPLE_MODE && activeView === "Queue";
  const assetScope = queueAssetsRoute ? "queue" : "catalog";
  const previousAssetScopeRef = useRef(assetScope);
  const loadedAssetsRef = useRef(loadedAssets);
  useLayoutEffect(() => { loadedAssetsRef.current = loadedAssets; }, [loadedAssets]);
  const loadedAssetsProjectIdRef = useRef(loadedAssetsProjectId);
  useLayoutEffect(() => { loadedAssetsProjectIdRef.current = loadedAssetsProjectId; }, [loadedAssetsProjectId]);
  // The visible route decides how much of the catalog it needs (`assetCatalogScopeForRoute`). It
  // is read at request time, so a job-event refresh fired while on a full-catalog route asks for
  // the full catalog too.
  const setupHydrationRoute = isDesktopShell && setupCompleted === false && authenticated;
  const simpleHydrationRoute = !setupHydrationRoute && uiMode === SIMPLE_MODE;
  const hydrationRouteName = setupHydrationRoute ? "Setup" : simpleHydrationRoute ? simpleActiveScreen : activeView;
  const routeCatalogScope = assetCatalogScopeForRoute(hydrationRouteName, { simple: simpleHydrationRoute });
  const routeCatalogScopeRef = useRef(routeCatalogScope);
  useLayoutEffect(() => { routeCatalogScopeRef.current = routeCatalogScope; }, [routeCatalogScope]);
  // The change cursor of the committed catalog (`{ projectId, cursor, scope }`). It advances only
  // when a load's result is actually applied (onSuccess), so an aborted or superseded refresh
  // re-asks from the last cursor the catalog really reflects. Every path that empties the catalog
  // drops it, so the next load is a full read instead of a merge into nothing.
  const catalogCursorRef = useRef(null);
  const wideningProjectIdRef = useRef(null);
  // The project whose widen last FAILED on the current route entry. A failure is not retried on
  // the re-render its own error status causes; entering a route again clears it (effect below).
  const wideningFailedForRef = useRef(null);
  // The scope of the catalog the shell last committed (`{ projectId, scope }`), as render state so
  // `assetCatalogComplete` below follows it. `scope` is null for a cursor-less (Queue) load.
  const [committedCatalogScope, setCommittedCatalogScope] = useState(null);
  const loadCursorsRef = useRef(new WeakMap());
  const loadCatalogAssets = useCallback(async (projectId, token, options) => {
    const known = catalogCursorRef.current;
    const held = known?.projectId === projectId && loadedAssetsProjectIdRef.current === projectId
      ? known
      : null;
    // A full catalog already held is never narrowed back to the Library scope: it is a superset
    // of what a Library route renders, and narrowing would make the next full-catalog route pay
    // the whole read again. A cursor only continues the scope that issued it — the server's
    // incremental read filters the journal by the CURRENT scope, so widening from a Library
    // cursor would silently skip every unchanged Character Studio asset.
    const scope = routeCatalogScopeRef.current === "all" || held?.scope === "all" ? "all" : "library";
    const since = held?.scope === scope ? held.cursor : "";
    const payload = await assetsApi.summaryChangesIncludingHidden(projectId, since, token, options, { scope });
    // The endpoint always answers with a change set. Anything else (an empty or unreadable body)
    // would otherwise normalize to an empty RESET: it would blank the catalog and drop its
    // cursor, so the next refresh re-reads everything.
    if (payload === null || typeof payload !== "object") {
      throw new Error("The asset list response was empty or incomplete");
    }
    const changes = normalizeAssetChanges(payload);
    const items = changes.reset ? changes.assets : mergeAssetChanges(loadedAssetsRef.current, changes);
    loadCursorsRef.current.set(items, changes.cursor ? { projectId, cursor: changes.cursor, scope } : null);
    return items;
  }, []);

  const committedHydrationRouteRef = useRef(null);

  const previousHydrationProjectIdRef = useRef(null);

  // Project changes reset only project-owned catalogs. Global models/training
  // metadata and shared shell state survive. useLayoutEffect prevents the next
  // project from painting the previous project's unscoped hook state.
  useLayoutEffect(() => {
    const nextProjectId = activeProject?.id ?? null;
    const previousProjectId = previousHydrationProjectIdRef.current;
    if (previousProjectId === nextProjectId) {
      return;
    }
    previousHydrationProjectIdRef.current = nextProjectId;
    if (previousProjectId !== null) {
      // Discarded catalogs must reload on a return visit. Leave pending entries
      // available for the route effect to abort their original requests.
      for (const domain of PROJECT_HYDRATION_DOMAINS) {
        const key = hydrationLedgerKey(domain, previousProjectId);
        if (hydrationLedgerRef.current.get(key)?.status !== "loading") {
          hydrationLedgerRef.current.delete(key);
        }
      }
      catalogCursorRef.current = null;
      setAssets([]);
      setLoadedAssetsProjectId(null);
      setAssetLoadState({
        projectId: nextProjectId,
        status: nextProjectId ? "loading" : "idle",
        error: "",
      });
      setCharacters([]);
      setSavedVoices([]);
      setPersonTracks([]);
      setTimelines([]);
      setTimelinesProjectId(null);
      setPresets([]);
      setPromptBatches([]);
      setLoras([]);
      setTrainingDatasets([]);
      setTrainingDatasetsProjectId(null);
      setTrainingDatasetsError("");
      setSelectedTimelineId(null);
      setActiveTimeline(null);
    }
  }, [activeProject?.id, setActiveTimeline, setAssetLoadState, setAssets, setCharacters, setLoadedAssetsProjectId, setLoras, setPersonTracks, setPresets, setPromptBatches, setSavedVoices, setSelectedTimelineId, setTimelines, setTimelinesProjectId, setTrainingDatasets, setTrainingDatasetsError, setTrainingDatasetsProjectId]);

  const refreshMacCapabilities = useCallback(async ({ signal } = {}) => {
    const requestId = macCapabilitiesRequestRef.current + 1;
    macCapabilitiesRequestRef.current = requestId;
    // Preserve the last payload for inert Mac-gating helpers, but it is not authorization for
    // decoder reconciliation/submission while this request is unsettled.
    setMacCapabilitiesAuthoritative(false);
    setMacCapabilitiesLoading(true);
    try {
      const value = await systemApi.capabilitiesMac(token, { signal });
      if (signal?.aborted || macCapabilitiesRequestRef.current !== requestId) {
        return false;
      }
      if (!isValidCapabilitiesPayload(value)) {
        throw new Error("the API returned an invalid capability response");
      }
      setMacCapabilities(value);
      setMacCapabilitiesAuthoritative(true);
      setMacCapabilitiesError("");
      return true;
    } catch (err) {
      if (
        isAbortError(err) ||
        signal?.aborted ||
        macCapabilitiesRequestRef.current !== requestId
      ) {
        return false;
      }
      setMacCapabilitiesError(
        `Could not load engine capabilities: ${err?.message || "unknown error"}`,
      );
      return false;
    } finally {
      if (macCapabilitiesRequestRef.current === requestId) {
        setMacCapabilitiesLoading(false);
      }
    }
  }, [setMacCapabilities, setMacCapabilitiesAuthoritative, setMacCapabilitiesError, setMacCapabilitiesLoading, token]);

  const refreshShellData = useCallback(async ({ signal } = {}) => {
    const fetchInitial = async (domain, label, load, fallback, optional = false) => {
      try {
        const value = await load(token, { signal });
        setDomainError(domain, "");
        return { label, value, error: "" };
      } catch (err) {
        if (isAbortError(err)) {
          return { label, value: fallback, error: "", aborted: true };
        }
        const error = optional ? "" : `${label}: ${err.message}`;
        setDomainError(domain, error);
        return { label, value: fallback, error, failed: true };
      }
    };
    const projectsPromise = fetchInitial(
      "projects",
      "Projects",
      projectsApi.projects,
      [],
    ).then((result) => {
      if (result.aborted) return result;
      applySuccessfulProjectRefresh(result, setProjects, setActiveProject);
      setProjectsLoaded(true);
      return result;
    });
    // This optional surface must not hold up shell hydration. Its own state keeps alternate
    // decoder requests fail-closed and gives affected users retry/reset recovery on failure.
    void refreshMacCapabilities({ signal });
    const shellPromises = [
      fetchInitial("jobs", "Jobs", jobsApi.list, []).then((result) => {
        if (result.aborted) return result;
        setJobs((current) => mergeFreshJobs(current, result.value));
        setQueueSummary(null);
        return result;
      }),
      fetchInitial("workers", "Workers", systemApi.workers, []).then((result) => {
        if (result.aborted) return result;
        setWorkers(result.value.sort(sortWorkers));
        return result;
      }),
    ];
    await Promise.all([projectsPromise, ...shellPromises]);
  }, [refreshMacCapabilities, setActiveProject, setDomainError, setJobs, setProjects, setProjectsLoaded, setQueueSummary, setWorkers, token]);

  const refreshTrainingTargets = useCallback(async ({ signal } = {}) => {
    if (!residentDomainsRef.current.has("trainingTargets")) return refreshFailure("inactive");
    try {
      const catalog = await trainingApi.targets(token, { signal });
      if (signal?.aborted || !residentDomainsRef.current.has("trainingTargets")) return refreshFailure("aborted");
      setTrainingTargets(catalog);
      setTrainingTargetsError("");
      domainErrors.trainingTargets("");
      return refreshSuccess(catalog);
    } catch (err) {
      if (isAbortError(err)) return refreshFailure("aborted", err);
      setTrainingTargetsError(err.message);
      domainErrors.trainingTargets(err.message);
      return refreshFailure("error", err);
    }
  }, [domainErrors, setTrainingTargets, setTrainingTargetsError, token]);

  const refreshTrainingPresets = useCallback(async ({ signal } = {}) => {
    if (!residentDomainsRef.current.has("trainingPresets")) return refreshFailure("inactive");
    try {
      const catalog = await trainingApi.presets(token, { signal });
      if (signal?.aborted || !residentDomainsRef.current.has("trainingPresets")) return refreshFailure("aborted");
      setTrainingPresets(catalog);
      setTrainingPresetsError("");
      domainErrors.trainingPresets("");
      return refreshSuccess(catalog);
    } catch (err) {
      if (isAbortError(err)) return refreshFailure("aborted", err);
      setTrainingPresetsError(err.message);
      domainErrors.trainingPresets(err.message);
      return refreshFailure("error", err);
    }
  }, [domainErrors, setTrainingPresets, setTrainingPresetsError, token]);

  const refreshAssets = useProjectScopedList({
    token, activeProject, activeProjectRef, resident: residentDomains.has("assets"), scopeKey: assetScope,
    // Each job image asks for a refresh. A large project's first (full) read takes longer than
    // that cadence, so aborting it for each newer refresh meant it never committed its change
    // cursor and every refresh re-read the whole catalog. Let it land, then follow up from it.
    coalesce: true,
    load: (projectId, token, options) => queueAssetsRoute
      ? loadQueueAssets(projectId, token, options, jobsRef.current, loadedAssetsRef.current)
      : loadCatalogAssets(projectId, token, options),
    setItems: setAssets,
    setError: domainErrors.assets,
    onStart: (projectId) => {
      setAssetLoadState((current) => loadedAssetsProjectId === projectId
        ? { ...current, projectId, error: "" }
        : { projectId, status: "loading", error: "" });
      return beginAssetRequest();
    },
    onSuccess: (items, projectId) => {
      // Queue loads (and any result without a cursor) leave no cursor: the next catalog load is
      // a full read.
      catalogCursorRef.current = loadCursorsRef.current.get(items) ?? null;
      // A coalesced follow-up starts as soon as this load settles, before React renders it: it
      // must already see this catalog as held, or it would read the whole catalog again.
      loadedAssetsRef.current = items;
      loadedAssetsProjectIdRef.current = projectId;
      setCommittedCatalogScope({ projectId, scope: catalogCursorRef.current?.scope ?? null });
      setLoadedAssetsProjectId(projectId);
      setSelectedAssetId((current) => reconcileSelectedAssetId(items, current));
      setAssetLoadState({ projectId, status: "ready", error: "" });
    },
    onError: (error, projectId) => setAssetLoadState({ projectId, status: "error", error: error.message }),
    onSettled: ({ context }) => settleAssetRequest(context),
  });

  useEffect(() => {
    if (!ready) {
      return;
    }
    hydrationLedgerRef.current.clear();
    const controller = new AbortController();
    refreshShellData({ signal: controller.signal });
    return () => controller.abort();
  }, [ready, refreshShellData, token]);

  // Publish only committed route ownership for cleanup/reuse decisions.
  useLayoutEffect(() => {
    const setupRoute =
      isDesktopShell && setupCompleted === false && authenticated;
    const simpleRoute = !setupRoute && uiMode === SIMPLE_MODE;
    const route = setupRoute
      ? "Setup"
      : simpleRoute
        ? simpleActiveScreen
        : activeView;
    const committedRoute = {
      route,
      simple: simpleRoute,
      projectId: activeProject?.id ?? null,
    };
    committedHydrationRouteRef.current = committedRoute;
    return () => {
      if (committedHydrationRouteRef.current === committedRoute) {
        committedHydrationRouteRef.current = null;
      }
    };
  });

  // Eviction accompanies a committed route change. Requests from the previous
  // page cannot repopulate catalogs after their ownership has ended.
  useLayoutEffect(() => {
    residentDomainsRef.current = residentDomains;
    const ledger = hydrationLedgerRef.current;
    if (previousAssetScopeRef.current !== assetScope) {
      previousAssetScopeRef.current = assetScope;
      const key = hydrationLedgerKey("assets", activeProject?.id);
      ledger.get(key)?.abort?.();
      ledger.delete(key);
      loadedAssetsRef.current = [];
      catalogCursorRef.current = null;
      setAssets([]);
      setLoadedAssetsProjectId(null);
      setAssetLoadState({ projectId: activeProject?.id ?? null, status: "loading", error: "" });
    }
    for (const [key, entry] of ledger) {
      if (!residentDomains.has(key.split(":")[0])) {
        entry.abort?.();
        ledger.delete(key);
      }
    }
    if (!residentDomains.has("assets")) {
      catalogCursorRef.current = null;
      setAssets([]);
      setLoadedAssetsProjectId(null);
      setSelectedAssetId(null);
      setAssetLoadState({ projectId: null, status: "idle", error: "" });
    }
    if (!residentDomains.has("trainingTargets")) {
      setTrainingTargets({ schemaVersion: 1, targets: [] });
      setTrainingTargetsError("");
    }
    if (!residentDomains.has("trainingPresets")) {
      setTrainingPresets({ schemaVersion: 1, presets: [] });
      setTrainingPresetsError("");
    }
  }, [residentDomains, assetScope, activeProject?.id, setAssetLoadState, setAssets, setLoadedAssetsProjectId, setSelectedAssetId, setTrainingPresets, setTrainingPresetsError, setTrainingTargets, setTrainingTargetsError]);

  const hydrationRefreshers = useMemo(() => ({
    assets: refreshAssets, characters: refreshCharacters, savedVoices: refreshSavedVoices,
    loras: refreshLoras, presets: refreshPresets, promptBatches: refreshPromptBatches,
    trainingDatasets: refreshTrainingDatasets, personTracks: refreshPersonTracks, timelines: refreshTimelines,
    models: (_id, options) => refreshModels(options),
    trainingTargets: (_id, options) => refreshTrainingTargets(options),
    trainingPresets: (_id, options) => refreshTrainingPresets(options),
  }), [refreshAssets, refreshCharacters, refreshLoras, refreshModels, refreshPersonTracks, refreshPresets, refreshPromptBatches, refreshSavedVoices, refreshTimelines, refreshTrainingDatasets, refreshTrainingPresets, refreshTrainingTargets]);
  const hydrationRefresher = useCallback((domain) => hydrationRefreshers[domain], [hydrationRefreshers]);

  const ensureHydrationDomain = useCallback((domain, projectId, options = {}) => {
    if (isProjectHydrationDomain(domain) && !projectId) {
      return Promise.resolve(refreshFailure("missing-project"));
    }
    const ledger = hydrationLedgerRef.current;
    const key = hydrationLedgerKey(domain, projectId);
    const current = ledger.get(key);
    if (current?.status === "ready") {
      return Promise.resolve(refreshSuccess());
    }
    if (current?.status === "loading") {
      return current.promise;
    }
    const refresh = hydrationRefresher(domain);
    if (!refresh) {
      return Promise.resolve(refreshFailure("missing-refresher"));
    }
    const { abort: abortRequest = null, ...refreshOptions } = options;
    const entry = { status: "loading", promise: null, abort: abortRequest };
    entry.promise = Promise.resolve()
      .then(() => refresh(projectId, refreshOptions))
      .then((result) => {
        const normalized = result?.ok === true
          ? result
          : result?.ok === false
            ? result
            : refreshFailure("error", new Error(`${domain} refresh did not report success`));
        if (ledger.get(key) === entry) {
          ledger.set(
            key,
            normalized.ok
              ? { status: "ready" }
              : { status: "error", reason: normalized.reason, error: normalized.error },
          );
        }
        return normalized;
      })
      .catch((error) => {
        const result = refreshFailure("error", error);
        if (ledger.get(key) === entry) {
          ledger.set(key, { status: "error", reason: result.reason, error });
        }
        return result;
      });
    ledger.set(key, entry);
    return entry.promise;
  }, [hydrationRefresher]);

  // Hydrate only catalogs used by the visible page. Shared dependencies can
  // survive a route change; an evicted catalog always reloads on its next visit.
  useEffect(() => {
    if (!ready || !projectsLoaded) {
      return;
    }
    const setupRoute =
      isDesktopShell && setupCompleted === false && authenticated;
    const simpleRoute = !setupRoute && uiMode === SIMPLE_MODE;
    const route = setupRoute
      ? "Setup"
      : simpleRoute
        ? simpleActiveScreen
        : activeView;
    const domains = hydrationDomainsForRoute(route, { simple: simpleRoute });
    const projectId = activeProject?.id ?? null;
    const started = [];
    const hydrationLedger = hydrationLedgerRef.current;

    domains.forEach((domain) => {
      if (isProjectHydrationDomain(domain) && !projectId) {
        return;
      }
      const key = hydrationLedgerKey(domain, projectId);
      const current = hydrationLedger.get(key);
      if (current?.status === "loading") {
        started.push({ domain, key });
        return;
      }
      if (current?.status === "ready") {
        return;
      }
      started.push({ domain, key });
      const controller = new AbortController();
      ensureHydrationDomain(domain, projectId, {
        signal: controller.signal,
        abort: () => controller.abort(),
      });
    });

    return () => {
      const next = committedHydrationRouteRef.current;
      const nextDomains = next
        ? new Set([
            ...hydrationDomainsForRoute(next.route, { simple: next.simple }),
            ...hydrationDomainsForRoute(next.route, {
              simple: next.simple,
              deferred: true,
            }),
          ])
        : new Set();
      started.forEach(({ domain, key }) => {
        if (next?.projectId === projectId && nextDomains.has(domain)) return;
        const entry = hydrationLedger.get(key);
        if (entry?.status === "loading") entry.abort?.();
        hydrationLedger.delete(key);
      });
    };
  }, [
    activeProject?.id,
    activeView,
    authenticated,
    ensureHydrationDomain,
    projectsLoaded,
    ready,
    setupCompleted,
    simpleActiveScreen,
    token,
    uiMode,
  ]);

  // Entering a full-catalog route while only the Library slice is loaded (e.g. Library → Character
  // Studio): the ledger already counts "assets" as ready, so widen it here. The read is a reset in
  // the full scope; the Library slice stays rendered until the wider catalog replaces it, the same
  // way a route's first load renders an empty catalog until it lands. Once widened, the cursor's
  // scope is "all" and this stays quiet for the rest of the project session.
  //
  // A failed widen leaves the Library slice and an "error" status, and the hydration ledger still
  // counts "assets" as ready from the Library load — so nothing else would ever retry it. It is
  // retried on the next route entry (leaving and coming back, or another full-catalog route), but
  // not on the re-render its own error causes, which would spin. This reset is declared before the
  // widening effect so a route entry clears the failure before that effect reads it.
  useEffect(() => {
    wideningFailedForRef.current = null;
  }, [activeProject?.id, hydrationRouteName, simpleHydrationRoute]);
  useEffect(() => {
    const projectId = activeProject?.id;
    const status = activeAssetLoadState.status;
    if (
      !ready ||
      !projectsLoaded ||
      !projectId ||
      queueAssetsRoute ||
      routeCatalogScope !== "all" ||
      !residentDomains.has("assets") ||
      (status !== "ready" && status !== "error")
    ) {
      return;
    }
    const held = catalogCursorRef.current;
    if (held?.projectId !== projectId || held.scope !== "library" || wideningProjectIdRef.current === projectId) {
      return;
    }
    if (wideningFailedForRef.current === projectId) {
      return;
    }
    // One widen in flight per project: the asset list is latest-result, so re-issuing it on a
    // re-render would abort the multi-second read it is waiting on.
    wideningProjectIdRef.current = projectId;
    wideningFailedForRef.current = null;
    void refreshAssets(projectId)
      .then((result) => {
        if (result?.ok === false && result.reason === "error") wideningFailedForRef.current = projectId;
      })
      .finally(() => {
        if (wideningProjectIdRef.current === projectId) wideningProjectIdRef.current = null;
      });
  }, [ready, projectsLoaded, activeProject?.id, queueAssetsRoute, routeCatalogScope, hydrationRouteName, simpleHydrationRoute, residentDomains, activeAssetLoadState.status, refreshAssets]);

  // The default Library route paints from its project asset request first. Only
  // after that catalog settles do we hydrate the secondary detail-panel domains:
  // characters power "Move to Character", while models power image VQA and audio
  // model metadata. This keeps startup assets-first without leaving direct Library
  // entry with permanently incomplete controls.
  useEffect(() => {
    if (
      !ready ||
      !projectsLoaded ||
      uiMode === SIMPLE_MODE ||
      activeView !== "Library" ||
      !activeProject?.id ||
      activeAssetLoadState.status !== "ready" ||
      !hasLibraryConsumerAsset
    ) {
      return;
    }
    const domains = hydrationDomainsForRoute("Library", { deferred: true });
    const startedKeys = [];
    const hydrationLedger = hydrationLedgerRef.current;
    domains.forEach((domain) => {
      const key = hydrationLedgerKey(domain, activeProject.id);
      const current = hydrationLedger.get(key);
      if (current?.status !== "ready") {
        startedKeys.push(key);
      }
      const controller = new AbortController();
      ensureHydrationDomain(domain, activeProject.id, {
        signal: controller.signal,
        abort: () => controller.abort(),
      });
    });
    return () => {
      const next = committedHydrationRouteRef.current;
      const nextDomains = next
        ? new Set([
            ...hydrationDomainsForRoute(next.route, { simple: next.simple }),
            ...hydrationDomainsForRoute(next.route, {
              simple: next.simple,
              deferred: true,
            }),
          ])
        : new Set();
      if (
        next?.projectId === activeProject.id &&
        domains.every((domain) => nextDomains.has(domain))
      ) {
        return;
      }
      startedKeys.forEach((key) => {
        const entry = hydrationLedger.get(key);
        if (entry?.status === "loading") {
          entry.abort?.();
          hydrationLedger.delete(key);
        }
      });
    };
  }, [
    activeAssetLoadState.status,
    activeProject?.id,
    activeView,
    ensureHydrationDomain,
    hasLibraryConsumerAsset,
    projectsLoaded,
    ready,
    uiMode,
  ]);

  const queueOutputIds = queueAssetsRoute ? queueAssetRequestKey(jobsRef.current ?? []) : "";
  useEffect(() => {
    if (ready && projectsLoaded && queueAssetsRoute && activeProject?.id && queueOutputIds) void refreshAssets(activeProject.id);
  }, [ready, projectsLoaded, queueAssetsRoute, activeProject?.id, queueOutputIds, refreshAssets]);

  const loadLaunchDomains = useCallback(async (view, projectId) => {
    const domains = hydrationDomainsForRoute(view);
    const results = await Promise.all(domains.map((domain) => ensureHydrationDomain(domain, projectId)));
    const failed = results.filter((result) => result?.ok !== true);
    return failed.length ? { ok: false, failures: failed } : refreshSuccess();
  }, [ensureHydrationDomain]);

  // Recipe handoffs request navigation and hydration in the same event. Wait
  // for the destination to commit before acquiring its catalogs.
  const hydrateLaunchDomains = useCallback((view, projectId = activeProjectRef.current?.id) => {
    const route = committedHydrationRouteRef.current;
    if (route?.route === view && !route.simple && route.projectId === projectId) {
      return loadLaunchDomains(view, projectId);
    }
    return new Promise((resolve) => launchHydrationsRef.current.add({ view, projectId, resolve }));
  }, [activeProjectRef, loadLaunchDomains]);
  useEffect(() => {
    for (const request of launchHydrationsRef.current) {
      launchHydrationsRef.current.delete(request);
      const route = committedHydrationRouteRef.current;
      if (route?.route === request.view && !route.simple && route.projectId === request.projectId) {
        void loadLaunchDomains(request.view, request.projectId).then(request.resolve);
      } else {
        request.resolve(refreshFailure("stale"));
      }
    }
  });
  useEffect(() => () => {
    for (const request of launchHydrationsRef.current) request.resolve(refreshFailure("aborted"));
    launchHydrationsRef.current.clear();
  }, []);
  // SW-7473: catalogs a tool needs on whatever page it opens over — the Prompt Builder's target
  // picker lists every studio's models from any page, including pages that never load the model
  // catalog. Shares the route ledger, so a catalog already loaded or loading is not fetched again.
  const ensureCatalogDomains = useCallback(
    (domains) => Promise.all(domains.map((domain) => ensureHydrationDomain(domain, activeProjectRef.current?.id))),
    [activeProjectRef, ensureHydrationDomain],
  );
  const context = useAppDomainValue({
    refreshMacCapabilities,
    ensureCatalogDomains,
  });
  // False while this route needs the full catalog but the shell still holds only the Library slice
  // (it is being widened). A non-empty catalog is then NOT the whole catalog, so any one-shot
  // "drop restored ids the catalog does not hold" validation must wait for this — otherwise a
  // restored Character Studio reference is discarded before the full catalog lands.
  const assetCatalogComplete = !(
    routeCatalogScope === "all" &&
    committedCatalogScope?.projectId === (activeProject?.id ?? null) &&
    committedCatalogScope?.scope === "library"
  );

  return { ...context, refreshAssets, hydrateLaunchDomains, assetCatalogComplete, context };
}
