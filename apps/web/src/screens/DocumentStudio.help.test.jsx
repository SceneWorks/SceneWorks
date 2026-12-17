// SW-7501 — the top-bar help icon opens Document Studio's Advanced section while it is open, and
// the page topic otherwise. Reads the target the shell would open from the real docs/help corpus.
import React, { act } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { mountRoot, settle, unmountRoot } from "../testUtils/dom.js";
import { HelpActionsContext } from "../help/helpActions.js";
import { helpIconTarget, testHelpActions } from "../testUtils/helpTarget.js";

let helpActions;
const HelpShell = ({ children }) => <HelpActionsContext.Provider value={helpActions}>{children}</HelpActionsContext.Provider>;
import { withAppContext } from "../main.testSupport.jsx";
import { DocumentStudio } from "./DocumentStudio.jsx";

const SENSENOVA = { id: "sensenova_u1_8b_infographic_v3", name: "SenseNova-U1 8B Infographic V3", type: "image", capabilities: ["text_to_image", "interleave"] };
const context = (imageModels) => ({
  activeProject: { id: "project-1", name: "Noir" },
  assets: [],
  createInterleaveJob: vi.fn(),
  createModelDownloadJob: vi.fn(),
  documentLocalJobs: [],
  gpuOptions: ["auto"],
  imageModels,
  jobAction: () => {},
  rememberLocalGenerationJob: vi.fn(),
  requestedGpu: "auto",
  setActiveView: vi.fn(),
  setRequestedGpu: () => {},
});
const target = () => helpIconTarget(helpActions, "advanced", "Document");

describe("Document Studio help sub-views (SW-7501)", () => {
  let container;
  let root;
  beforeEach(() => {
    globalThis.IS_REACT_ACT_ENVIRONMENT = true;
    helpActions = testHelpActions();
    window.localStorage.clear();
    ({ container, root } = mountRoot());
  });
  afterEach(async () => {
    await unmountRoot(root, container);
  });

  async function render(imageModels) {
    await act(async () => root.render(<HelpShell>{withAppContext(context(imageModels), <DocumentStudio />)}</HelpShell>));
    await settle();
  }

  it("opens the Advanced section only while it is open", async () => {
    await render([SENSENOVA]);
    expect(target()).toEqual({ topic: "document-studio", anchor: null });
    const toggle = container.querySelector(".advanced-section-toggle");
    await act(async () => toggle.click());
    expect(toggle.getAttribute("aria-expanded")).toBe("true");
    expect(target()).toEqual({ topic: "document-studio", anchor: "advanced" });
    await act(async () => toggle.click());
    expect(target()).toEqual({ topic: "document-studio", anchor: null });
  });

  it("links the model gate and the empty results to their sections", async () => {
    await render([]);
    expect(container.querySelector('a.help-link[href="#help/document-studio/models-you-need"]')).toBeTruthy();
    await render([SENSENOVA]);
    expect(container.querySelector('a.help-link[href="#help/document-studio/compose-document"]')).toBeTruthy();
  });
});
