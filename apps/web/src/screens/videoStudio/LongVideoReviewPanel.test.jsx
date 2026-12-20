import React, { act, useState } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { AppContext } from "../../context/AppContext.js";
import { click, mountRoot, unmountRoot } from "../../testUtils/dom.js";
import { LongVideoReviewPanel } from "./LongVideoReviewPanel.jsx";

const videoWindows = {
  totalFrames: 482, windowFrames: 192, overlapFrames: 39, handoffStep: 2, blend: "linear",
  seed: "18446744073709551615", pauseAfterWindow: 1, previewOnPause: true,
  windows: [{ window: 0, prompt: "Opening shot" }, { window: 1, prompt: "Turn right", seed: "10" }],
};
const paused = {
  id: "pause-one", projectId: "project", type: "video_generate", status: "interrupted",
  payload: { model: "minimax_h3", prompt: "A trail at dusk", longVideoRevision: 1, advanced: { mlxQuantize: 8, steps: 4, videoWindows } },
  result: { longVideo: { status: "paused", earlyWindows: 2, windowCount: 3, blendSteps: 0, reusedCheckpoints: 1, previewWindow: 1 } },
};
const asset = {
  id: "output", projectId: "project", type: "video",
  file: { path: "media/continuous film.mp4", mimeType: "video/mp4" },
};

describe("continuous video attempt review", () => {
  let container;
  let root;
  let jobAction;
  let onPreview;
  beforeEach(() => {
    global.IS_REACT_ACT_ENVIRONMENT = true;
    ({ container, root } = mountRoot());
    jobAction = vi.fn(async () => ({ id: "second" }));
    onPreview = vi.fn();
  });

  afterEach(async () => unmountRoot(root, container));

  const button = (name) => [...container.querySelectorAll("button")].find((element) => element.textContent === name);

  function View({ jobs, assets = [], start = paused.id }) {
    const [id, setId] = useState(start);
    return (
      <AppContext.Provider value={{ jobs }}>
        <LongVideoReviewPanel projectId="project" jobs={jobs} assets={assets}
          selectedJobId={id} onSelectJob={setId} jobAction={jobAction} onOpenQueue={vi.fn()} onPreview={onPreview} />
      </AppContext.Provider>
    );
  }

  it.each(["minimax_h3", "ltx_2_3"])("reopens %s, plays its temporary preview and replaces only one window", async (model) => {
    const settings = model === "ltx_2_3" ? {
      ...videoWindows, totalFrames: 1027, windowFrames: 361, overlapFrames: 25,
    } : videoWindows;
    const job = {
      ...paused, payload: { ...paused.payload, model, fps: model === "ltx_2_3" ? 25 : 24,
        advanced: { ...paused.payload.advanced, videoWindows: settings } },
    };
    await act(async () => root.render(<View jobs={[job]} />));
    const preview = container.querySelector('video[aria-label="Window 2 preview"]');
    expect(preview.getAttribute("src")).toContain("/api/v1/projects/project/long-video/pause-one/preview");
    expect(container.querySelector("a[download]")).toBeNull();
    if (model === "ltx_2_3") expect(container.textContent).toContain("Starts at 13.440 s.");
    const prompt = container.querySelector("textarea");
    expect(prompt.value).toBe("Turn right");
    await act(async () => {
      const value = Object.getOwnPropertyDescriptor(window.HTMLTextAreaElement.prototype, "value");
      value.set.call(prompt, "Turn left");
      prompt.dispatchEvent(new window.Event("input", { bubbles: true }));
    });
    await click(button("Review selected window"));
    expect(jobAction).toHaveBeenLastCalledWith(job, "retry", {
      body: { payloadChanges: { advanced: {
        ...job.payload.advanced,
        videoWindows: { ...settings, windows: [settings.windows[0], { window: 1, prompt: "Turn left", seed: "10" }] },
      } } },
    });
    await click(button("Resume final render"));
    const final = jobAction.mock.calls.at(-1)[2].body.payloadChanges.advanced.videoWindows;
    expect(final).not.toHaveProperty("pauseAfterWindow");
    expect(final).not.toHaveProperty("previewOnPause");
    expect(final.windows[1].prompt).toBe("Turn left");
  });

  it("keeps obsolete attempts read-only, cancels the current job and exposes only published final media", async () => {
    const retry = {
      ...paused, id: "second", status: "running", sourceJobId: paused.id,
      payload: { ...paused.payload, longVideoRevision: 2 },
      result: { longVideo: { ...paused.result.longVideo, status: "rendering" } },
    };
    await act(async () => root.render(<View jobs={[retry, paused]} />));
    expect(container.querySelector("video")).toBeNull();
    expect(button("Resume final render")).toBeUndefined();
    await click(button("Open newer attempt"));
    await click(button("Cancel"));
    expect(jobAction).toHaveBeenLastCalledWith(retry, "cancel");
    expect(button("Play completed video")).toBeUndefined();
    const complete = {
      ...retry, status: "completed",
      result: { longVideo: { status: "complete", frameCount: 482, audioSampleCount: 642667 }, assetIds: [asset.id] },
    };
    await act(async () => root.render(<View jobs={[complete, paused]} assets={[asset]} />));
    expect(container.querySelector("a[download]").getAttribute("href")).toContain("/media/continuous%20film.mp4");
    await click(button("Play completed video"));
    expect(onPreview).toHaveBeenCalledWith(asset, [asset]);
  });
});
