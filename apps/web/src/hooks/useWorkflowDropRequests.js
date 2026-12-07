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
    // A failed chunk load is retried by the next request rather than remembered.
    hostImport = null;
    throw error;
  });
  return hostImport;
}

export function useWorkflowDropRequests({ enabled = true, projectId = null } = {}) {
  const [request, setRequest] = useState(null);
  const [Host, setHost] = useState(null);

  // `useWorkflowDrop` ignores both kinds of request until the access gate opens, so a request made
  // before then is not recorded (and loads nothing). The project is recorded because the hook drops an
  // offer still in flight when the project changes.
  const send = useCallback(
    (kind, target) => {
      if (!enabled) return;
      setRequest((current) => ({ id: (current?.id ?? 0) + 1, kind, target, projectId }));
    },
    [enabled, projectId],
  );
  const handleDroppedFile = useCallback((file) => send("file", file), [send]);
  const offerAssetWorkflow = useCallback((asset) => send("asset", asset), [send]);

  useEffect(() => {
    if (!request || Host) return undefined;
    let current = true;
    importWorkflowDropHost().then(
      (module) => {
        if (current) setHost(() => module.WorkflowDropHost);
      },
      // Silence, as for any drop the inspector cannot act on; the next request retries the load.
      () => {},
    );
    return () => {
      current = false;
    };
  }, [request, Host]);

  return { Host, request, handleDroppedFile, offerAssetWorkflow };
}
