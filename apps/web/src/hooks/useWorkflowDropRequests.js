import { useCallback, useEffect, useState } from "react";

import { trackedLazyImport } from "../components/LazyScreen.jsx";

// The first-paint half of the dropped-workflow offer (sc-15951, sc-15952).
//
// Opening an offer is always an interaction: a file dropped where no dropzone claims it, or "Use this
// recipe" on an imported asset. So `useWorkflowDrop`, its replay validation and the panel load with
// `WorkflowDropHost` on the first such request instead of with the app shell. This hook only takes
// the requests and loads the host; the host hands each request to `useWorkflowDrop` unchanged.
//
// Requests made before the host has loaded collapse to the latest one, which is what the hook does
// anyway: each new drop or asset request supersedes the one before it.

let hostImport = null;

function importWorkflowDropHost() {
  hostImport ??= trackedLazyImport(() => import("../components/WorkflowDropHost.jsx")).catch((error) => {
    // A failed chunk load is retried (by Try again or the next request) rather than remembered.
    hostImport = null;
    throw error;
  });
  return hostImport;
}

export function useWorkflowDropRequests({ enabled = true, projectId = null } = {}) {
  const [request, setRequest] = useState(null);
  const [Host, setHost] = useState(null);
  // A failed load keeps the request; App shows the lazy-interaction notice, whose Try again reloads
  // the host, which then handles that request.
  const [load, setLoad] = useState({ attempt: 0, failed: false });

  // `useWorkflowDrop` ignores both kinds of request until the access gate opens, and an asset request
  // without a project, so such a request is not recorded (and loads nothing). The project is recorded
  // because the hook drops an offer still in flight when the project changes.
  const send = useCallback(
    (kind, target) => {
      if (!enabled || (kind === "asset" && !projectId)) return;
      setRequest((current) => ({ id: (current?.id ?? 0) + 1, kind, target, projectId }));
    },
    [enabled, projectId],
  );
  const handleDroppedFile = useCallback((file) => send("file", file), [send]);
  const offerAssetWorkflow = useCallback((asset) => send("asset", asset), [send]);
  // Close an open offer (opening Help does, SW-7493), as the panel's own Close does. Before the
  // host has loaded there is no offer yet: the pending request goes instead (and with it a
  // failed-load notice, which is shown only for a request), and nothing loads.
  const dismiss = useCallback(() => setRequest((current) => current && Host && { ...current, id: current.id + 1, kind: "dismiss" }), [Host]);
  const retryLoad = useCallback(() => setLoad((current) => ({ attempt: current.attempt + 1, failed: false })), []);

  useEffect(() => {
    if (!request || Host) return undefined;
    let current = true;
    importWorkflowDropHost().then(
      (module) => {
        if (current) setHost(() => module.WorkflowDropHost);
      },
      () => {
        if (current) setLoad((state) => ({ ...state, failed: true }));
      },
    );
    return () => {
      current = false;
    };
  }, [request, Host, load.attempt]);

  return { Host, request, loadFailed: load.failed && !!request, retryLoad, handleDroppedFile, offerAssetWorkflow, dismiss };
}
