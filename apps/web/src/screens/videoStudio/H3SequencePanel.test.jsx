import React, { act, useState } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { apiFetch } from "../../api.js";
import { AppContext } from "../../context/AppContext.js";
import { click, mountRoot, setSelect, unmountRoot } from "../../testUtils/dom.js";
import { H3SequencePanel } from "./H3SequencePanel.jsx";

vi.mock("../../api.js", async (original) => ({ ...(await original()), apiFetch: vi.fn() }));

const asset = (id, displayName) => ({
  id, displayName, type: "video", projectId: "project",
  h3Continuity: { version: 2, tailFrames: 56 },
});
const assets = [asset("opening", "Opening"), asset("a", "Turn left"), asset("b", "Turn right")];
const segment = (id, videoFrames, audioSamples, other = {}) => ({
  assetId: id, videoFrames, audioSamples, hasAudio: true, ...other,
});
const opening = segment("opening", [0, 175], [0, 233333]);
const paths = {
  a: [opening, segment("a", [22, 192], [11, 87200], { join: { dropPreviousFrames: 17 }, audioFeather: [233000, 233960] })],
  b: [opening, segment("b", [22, 192], [0, 87200], { join: { dropPreviousFrames: 17 }, hasAudio: false })],
  opening: [segment("opening", [0, 192], [0, 256000])],
};
const result = (id) => ({
  plan: { frameCount: id === "opening" ? 192 : 345, width: 640, height: 384, audioSampleCount: 460000, takes: paths[id] },
  descendantAssetIds: id === "opening" ? ["a", "b"] : [],
});
const queued = {
  id: "job-a", projectId: "project", type: "timeline_export", status: "queued",
  payload: { h3SequenceTipAssetId: "a", audioFeatherSamples: 960 },
};

describe("linked take sequence review", () => {
  let container;
  let root;

  beforeEach(() => {
    global.IS_REACT_ACT_ENVIRONMENT = true;
    ({ container, root } = mountRoot());
    vi.mocked(apiFetch).mockImplementation(async (path, _token, options) => {
      if (options.method === "POST") return queued;
      const id = /\/assets\/([^/]+)\/h3-sequence/.exec(path)[1];
      return result(id);
    });
  });

  afterEach(async () => {
    await unmountRoot(root, container);
    vi.clearAllMocks();
  });

  const byButton = (label) => [...container.querySelectorAll("button")].find((button) => button.textContent === label);

  function View({ jobs = [], onUseRecipe = vi.fn(), onContinue = vi.fn() }) {
    const [tip, setTip] = useState("a");
    return (
      <AppContext.Provider value={{ jobs }}>
        <H3SequencePanel projectId="project" token="token" assets={assets} jobs={jobs}
          selectedTipId={tip} onSelectTip={setTip} featherMs={30} onChangeFeatherMs={vi.fn()}
          onContinue={onContinue} onUseRecipe={onUseRecipe} onPreview={vi.fn()} onCancel={vi.fn()} onOpenQueue={vi.fn()} />
      </AppContext.Provider>
    );
  }

  it("previews only the selected ordered path and queues the exact tip and feather", async () => {
    await act(async () => root.render(<View />));
    expect(apiFetch).toHaveBeenCalledWith(
      "/api/v1/projects/project/assets/a/h3-sequence?audioFeatherSamples=960", "token", expect.anything(),
    );
    expect(container.textContent).toContain("345 frames (14.38 s)");
    expect(container.textContent).toContain("30.0 ms audio feather");
    expect(container.querySelector(".h3-sequence-takes").textContent).not.toContain("Turn right");
    await click(byButton("Export this path"));
    expect(apiFetch).toHaveBeenLastCalledWith("/api/v1/projects/project/assets/a/h3-sequence", "token", {
      method: "POST", body: JSON.stringify({ audioFeatherSamples: 960 }),
    });
    expect(byButton("Export this path").disabled).toBe(true);

    for (const status of ["preparing", "saving", "running"]) {
      await act(async () => root.render(<View jobs={[{ ...queued, status, stage: "saving" }]} />));
      expect(byButton("Export this path").disabled).toBe(true);
      expect(container.querySelector("a[download]")).toBeNull();
    }
    const renderPath = "exports/turn left.mp4";
    await act(async () => root.render(<View jobs={[{ ...queued, status: "completed", result: { renderPath } }]} />));
    expect(container.textContent).toContain("Saving the sequence");
    expect(byButton("Export this path").disabled).toBe(true);
    expect(container.querySelector("a[download]")).toBeNull();

    await act(async () => root.render(<View jobs={[{
      ...queued, status: "completed", result: { renderPath, assetIds: ["published-render"] },
    }]} />));
    expect(byButton("Export this path").disabled).toBe(false);
    expect(container.querySelector("a[download]").getAttribute("href")).toContain("/exports/turn%20left.mp4");

    const tip = container.querySelector("select");
    await act(async () => setSelect(tip, "b"));
    expect(container.querySelector(".h3-sequence-takes").textContent).toContain("silent samples");
    expect(container.querySelector(".h3-sequence-takes").textContent).not.toContain("Turn left");
  });

  it("reports descendants before continuing or regenerating an interior take", async () => {
    const onUseRecipe = vi.fn(async () => ({ ok: true }));
    const onContinue = vi.fn();
    await act(async () => root.render(<View onUseRecipe={onUseRecipe} onContinue={onContinue} />));
    await click(byButton("Review from here"));
    expect(container.textContent).toContain("2 takes continue from this branch");
    await click(byButton("Continue from this take"));
    expect(onContinue).toHaveBeenCalledWith(assets[0]);
    await click(byButton("Regenerate take as a branch"));
    expect(onUseRecipe).toHaveBeenCalledWith(assets[0], { replaceH3Take: true });
  });
});
