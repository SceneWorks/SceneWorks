import React, { useId, useState } from "react";
import { useHelpSubView } from "../../help/useHelpSubView.js";
import { videoStudioHelp } from "./videoStudio.help.js";

const VIEWS = [
  ["batch", "Latest batch"],
  ["linked", "Linked takes"],
  ["continuous", "Continuous video"],
  ["upscale", "Upscale video"],
];

// Results area (studio layout simplification): a segmented switch between the latest batch
// (progress, recent assets, the Replace-person comparison) and the standalone SeedVR2 video
// upscaler, which used to be folded into Advanced. The upscaler is a post-process on an existing
// clip, independent of the compose form, so it lives with the results rather than the settings.
// Only the open view is mounted, the same contract the Advanced disclosure had for the upscaler.
export function VideoResultsArea({
  batch, linked = null, continuous = null, upscale, summary = null, selectedView = null, onSelectView = null,
}) {
  const [localView, setLocalView] = useState("batch");
  const requestedView = selectedView ?? localView;
  const panels = { batch, linked, continuous, upscale };
  const view = panels[requestedView] ? requestedView : "batch";
  const setView = onSelectView ?? setLocalView;
  const views = VIEWS.filter(([id]) => id !== "linked" && id !== "continuous" || Boolean(panels[id]));
  // Latest batch uses help for the current settings tab or generation mode.
  useHelpSubView(videoStudioHelp, { results: view === "batch" ? null : view });
  const baseId = useId();
  return (
    <section aria-label="Results" className="studio-results video-results">
      <div className="video-results-head">
        <div aria-label="Results view" className="video-results-switch" role="tablist">
          {views.map(([id, label]) => (
            <button
              aria-controls={view === id ? `${baseId}-${id}` : undefined}
              aria-selected={view === id}
              className={view === id ? "video-results-tab on" : "video-results-tab"}
              id={`${baseId}-${id}-tab`}
              key={id}
              onClick={() => setView(id)}
              role="tab"
              type="button"
            >
              {label}
            </button>
          ))}
        </div>
        {summary ? <span className="video-results-summary">{summary}</span> : null}
      </div>
      <div
        aria-labelledby={`${baseId}-${view}-tab`}
        className="video-results-body"
        id={`${baseId}-${view}`}
        role="tabpanel"
      >
        {panels[view]}
      </div>
    </section>
  );
}
