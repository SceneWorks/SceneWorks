// SW-7499 — the Simple Image screen reports its sub-view to the help icon: the open prompt
// helper, then the Text or Edit tab, each resolving to a "Simple UI" subsection of image-studio.

import React, { act } from "react";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { contexts, topics } from "virtual:help-topics";
import { AppContext } from "../context/AppContext.js";
import { HelpActionsContext, useHelpActions } from "../help/helpActions.js";
import { resolveHelpTarget } from "../help/helpContext.js";
import { reportedSubViews } from "../help/useHelpSubView.js";
import { click, mountRoot, unmountRoot } from "../testUtils/dom.js";
import { SimpleImageStudio } from "./SimpleImageStudio.jsx";
import { SimpleUiContext } from "./SimpleUiContext.js";
import { createStudioStateStore } from "./useStudioState.js";

vi.mock("../api.js", async (importOriginal) => ({ ...(await importOriginal()), apiFetch: vi.fn(async () => ({})) }));

const model = {
  id: "z_image", name: "Z Image", type: "image", family: "z-image", capabilities: ["text_to_image", "edit_image"],
  defaults: { resolution: "1024x1024" }, limits: { resolutions: ["1024x1024"] },
};

let root, container, shell;
function Shell({ children }) {
  shell = useHelpActions(() => {});
  return <HelpActionsContext.Provider value={shell}>{children}</HelpActionsContext.Provider>;
}
const target = () => resolveHelpTarget({ contexts, topics }, {
  mode: "simple", page: "image", subView: reportedSubViews({ mode: "simple", page: "image", reports: [...shell.reports] }),
});
const button = (text) => [...container.querySelectorAll("button")].find((node) => node.textContent.trim() === text);
const tile = (text) => [...container.querySelectorAll(".su-tile")].find((node) => node.querySelector(".su-tile-head")?.textContent.trim() === text);

beforeEach(() => {
  globalThis.IS_REACT_ACT_ENVIRONMENT = true;
  window.localStorage.clear();
  ({ container, root } = mountRoot());
});
afterEach(async () => { await unmountRoot(root, container); vi.clearAllMocks(); });

it("opens the Simple UI section for the open prompt helper or tab", async () => {
  const studioState = createStudioStateStore();
  await act(async () => root.render(
    <Shell>
      <AppContext.Provider value={{ imageModels: [model], models: [model], activeProject: { id: "project-1" } }}>
        <SimpleUiContext.Provider value={{ studioState, breakpoint: "desktop", openSheet: vi.fn(), closeSheet: vi.fn(), toast: vi.fn() }}>
          <SimpleImageStudio />
        </SimpleUiContext.Provider>
      </AppContext.Provider>
    </Shell>,
  ));
  expect(target()).toEqual({ topic: "image-studio", anchor: "simple-text-tab" });
  await click(tile("Refine"));
  expect(target()).toEqual({ topic: "image-studio", anchor: "simple-prompt-helpers" });
  await click(tile("Refine"));
  await click(button("Edit"));
  expect(target()).toEqual({ topic: "image-studio", anchor: "simple-edit-tab" });
  // With no source picked, the Edit tab's empty state links to the same section.
  expect(container.querySelector('a.help-link[href="#help/image-studio/simple-edit-tab"]')).not.toBeNull();
});

// SW-7505: an open sheet covers the top-bar icon, so the sheet's own "?" resolves the screen's
// reports, the open sheet first. The stand-in shell mounts the report the screen hands its sheet.
it.each([
  ["model", (c) => [...c.querySelectorAll(".su-select")].find((node) => node.textContent.includes("Z Image")), "simple-settings-bar", "sheet=model"],
  ["Size & aspect", (c) => [...c.querySelectorAll(".su-select")].find((node) => !node.textContent.includes("Z Image")), "simple-settings-bar", "sheet=size"],
  ["Add LoRA", (c) => c.querySelector(".su-lora-add"), "simple-settings-bar", "sheet=lora"],
  ["Prompt guide", () => button("Prompt guide"), "simple-prompt-helpers", "sheet=guide"],
])("opens the section for the open %s sheet", async (_name, opener, anchor, subView) => {
  const studioState = createStudioStateStore();
  let showReport;
  function SheetHost() {
    const [report, setReport] = React.useState(null);
    showReport = setReport;
    return report;
  }
  const open = (options) => showReport(options?.report ?? null);
  await act(async () => root.render(
    <Shell>
      <AppContext.Provider value={{ imageModels: [model], models: [model], activeProject: { id: "project-1" } }}>
        <SimpleUiContext.Provider value={{ studioState, breakpoint: "desktop", openSheet: open, openGuide: open, closeSheet: vi.fn(), toast: vi.fn() }}>
          <SimpleImageStudio />
          <SheetHost />
        </SimpleUiContext.Provider>
      </AppContext.Provider>
    </Shell>,
  ));
  expect(target()).toEqual({ topic: "image-studio", anchor: "simple-text-tab" });
  await click(opener(container));
  expect(reportedSubViews({ mode: "simple", page: "image", reports: [...shell.reports] })[0]).toBe(subView);
  expect(target()).toEqual({ topic: "image-studio", anchor });
  await act(async () => showReport(null));
  expect(target()).toEqual({ topic: "image-studio", anchor: "simple-text-tab" });
});
