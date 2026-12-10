// SW-7499 — Vector Studio reports the workflow it shows to the help icon, and its unavailable
// state links to help.

import React, { act } from "react";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { contexts, topics } from "virtual:help-topics";
import { AppContext } from "../context/AppContext.js";
import { HelpActionsContext, useHelpActions } from "../help/helpActions.js";
import { resolveHelpTarget } from "../help/helpContext.js";
import { reportedSubViews } from "../help/useHelpSubView.js";
import { mountRoot, unmountRoot } from "../testUtils/dom.js";
import { VectorStudio } from "./VectorStudio.jsx";

const REVISION_A = "1111111111111111111111111111111111111111";
const REVISION_B = "2222222222222222222222222222222222222222";
const raster = {
  id: "flux_schnell", name: "FLUX Schnell", type: "image", capabilities: ["text_to_image"], installState: "installed",
  cacheState: "complete", usable: true, macSupport: { supported: true }, candleSupport: { supported: true },
  downloads: [{ revision: REVISION_A }],
};
const vector = {
  id: "starvector_1b", name: "StarVector-1B", type: "vector", capabilities: ["image_to_svg"], installState: "installed",
  cacheState: "complete", downloads: [{ revision: REVISION_B }],
  vector: {
    acceptsTextGuidance: false, maxNewTokens: 7933, maxSvgBytes: 262144, maxWallTimeMs: 300000,
    providers: { mlx: { id: "mlx-starvector", available: true }, candle: { id: "candle-starvector", available: true } },
  },
};

let root, container, shell;
function Shell({ children }) {
  shell = useHelpActions(() => {});
  return <HelpActionsContext.Provider value={shell}>{children}</HelpActionsContext.Provider>;
}
const target = () => resolveHelpTarget({ contexts, topics }, {
  mode: "advanced", page: "VectorStudio",
  subView: reportedSubViews({ mode: "advanced", page: "VectorStudio", reports: [...shell.reports] }),
});
const tab = (label) => [...container.querySelectorAll("button")].find((button) => button.textContent === label);

beforeEach(() => {
  globalThis.IS_REACT_ACT_ENVIRONMENT = true;
  window.sessionStorage.clear();
  ({ root, container } = mountRoot());
});
afterEach(async () => { await unmountRoot(root, container); });

const render = (models) => act(async () => root.render(
  <Shell>
    <AppContext.Provider value={{
      activeProject: { id: "p1", name: "Vectors" }, assets: [], jobs: [], models,
      macCapabilities: { platform: "macos" }, macCapabilitiesAuthoritative: true,
      createVectorJob: vi.fn(), createVectorPromptWorkflow: vi.fn(), createModelDownloadJob: vi.fn(),
      setActiveView: vi.fn(), setSelectedAssetId: vi.fn(),
    }}>
      <VectorStudio />
    </AppContext.Provider>
  </Shell>,
));

it("opens the section for the workflow tab the page shows", async () => {
  await render([raster, vector]);
  expect(target()).toEqual({ topic: "vector-studio", anchor: "convert-image" });
  await act(async () => tab("Create from Prompt").click());
  expect(target()).toEqual({ topic: "vector-studio", anchor: "create-from-prompt" });
  await act(async () => tab("Convert Image").click());
  expect(target()).toEqual({ topic: "vector-studio", anchor: "convert-image" });
});

it("links the unavailable state to its help section", async () => {
  await render([]);
  expect(container.textContent).toContain("StarVector is unavailable");
  expect(container.querySelector('a.help-link[href="#help/vector-studio/starvector-is-unavailable"]')).not.toBeNull();
  expect(target()).toEqual({ topic: "vector-studio", anchor: "convert-image" });
});
