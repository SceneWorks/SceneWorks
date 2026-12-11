import React, { useEffect, useRef, useState } from "react";

import { useWorkflowDrop } from "../hooks/useWorkflowDrop.js";
import { LazyLoadErrorBoundary } from "./LazyScreen.jsx";
import { WorkflowDropPanel } from "./WorkflowDropPanel.jsx";

// The interaction half of the dropped-workflow offer, loaded by `useWorkflowDropRequests` on the first
// request. Once loaded, App keeps it mounted at the same place in every shell, so an open offer and a
// launch in progress survive the Simple/Advanced flip exactly as they did when the hook lived in App.
//
// `options` are `useWorkflowDrop`'s. `visible` is false while the access gate replaces both shells:
// the offer is kept, and shows again when the gate reopens.
export function WorkflowDropHost({ request, visible, panelAssets, canImport, options }) {
  const workflowDrop = useWorkflowDrop(options);
  const { handleDroppedFile, offerAssetWorkflow, dismiss } = workflowDrop;

  // A panel that fails to render shows the lazy-interaction notice in its place, not the app's root
  // error screen; Try again renders it afresh. The offer itself lives in the hook above and survives.
  const [panelAttempt, setPanelAttempt] = useState(0);

  const handledRef = useRef(0);
  useEffect(() => {
    if (!request || request.id === handledRef.current) return;
    handledRef.current = request.id;
    // App closes the offer, as the panel's own Close does (opening Help, SW-7493).
    if (request.kind === "dismiss") {
      dismiss();
      return;
    }
    // A project change dismisses an offer still in flight; a request that loaded the host across one
    // gets the same answer.
    if (request.projectId !== (options.projectId ?? null)) return;
    if (request.kind === "file") handleDroppedFile(request.target);
    else offerAssetWorkflow(request.target);
  }, [request, options.projectId, handleDroppedFile, offerAssetWorkflow, dismiss]);

  if (!visible || !workflowDrop.offer) return null;
  return (
    <LazyLoadErrorBoundary
      interaction
      key={panelAttempt}
      label="Workflow details"
      onRetry={() => setPanelAttempt((attempt) => attempt + 1)}
    >
      <WorkflowDropPanel
        assets={panelAssets}
        canImport={canImport}
        importState={workflowDrop.importState}
        missing={workflowDrop.missing}
        offer={workflowDrop.offer}
        onDismiss={workflowDrop.dismiss}
        onImport={workflowDrop.importImage}
        onUse={workflowDrop.useWorkflow}
      />
    </LazyLoadErrorBoundary>
  );
}
