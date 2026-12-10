// SW-7498 — help from the first-run screens: the setup wizard reports its step to the help icon
// and links to topics, and the "Create your first workspace" gate links to the workspaces topic.
// The gate's link is a plain anchor rather than a HelpLink, so the integrity test does not see it;
// this test checks every rendered `#help/...` address, on both screens, against docs/help.

import React, { act } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";

vi.mock("../api.js", () => ({
  apiFetch: vi.fn(async () => ({})),
  isAbortError: () => false,
}));

import { FirstRunProjectGate, navSections } from "../components/shell/ShellChrome.jsx";
import { HelpActionsContext, useHelpActions } from "../help/helpActions.js";
import { readHelpAddress } from "../help/helpAddress.js";
import { resolveHelpTarget } from "../help/helpContext.js";
import { externalGuideFiles } from "../help/externalGuides.js";
import { readHelpTopicFiles } from "../help/helpTopicFiles.js";
import { reportedSubViews } from "../help/useHelpSubView.js";
import { buildHelpCorpus } from "../help/topicFormat.js";
import { click, mountRoot, unmountRoot } from "../testUtils/dom.js";
import { SetupWizard } from "./SetupWizard.jsx";

const HELP_ROOT = resolve(dirname(fileURLToPath(import.meta.url)), "../../../../docs/help");
const corpus = buildHelpCorpus(
  [...readHelpTopicFiles(HELP_ROOT), ...externalGuideFiles(resolve(HELP_ROOT, ".."), HELP_ROOT).files],
  { appPages: navSections.flatMap((section) => section.items.map((item) => item.id)) },
);
const topics = new Map(corpus.topics.map((topic) => [topic.id, topic]));

let root, container, shell, open;
beforeEach(() => {
  globalThis.IS_REACT_ACT_ENVIRONMENT = true;
  ({ root, container } = mountRoot());
  open = vi.fn();
});
afterEach(() => { unmountRoot(root, container); vi.restoreAllMocks(); });

function Shell({ children }) {
  shell = useHelpActions(open);
  return <HelpActionsContext.Provider value={shell}>{children}</HelpActionsContext.Provider>;
}

const render = (node) => act(async () => root.render(<Shell>{node}</Shell>));
const wizard = () => (
  <SetupWizard jobs={[]} models={[]} onComplete={vi.fn()} onCreateProject={vi.fn()} onDownloadModel={vi.fn()} onOpenQueue={vi.fn()} />
);
const helpLinks = () => [...container.querySelectorAll('a[href^="#help"]')];
const buttonByText = (text) => [...container.querySelectorAll("button")].find((button) => button.textContent.trim() === text);
const subViews = () => reportedSubViews({ mode: "advanced", page: "SetupWizard", reports: [...shell.reports] });
const helpIconTarget = () => resolveHelpTarget(
  { contexts: corpus.contexts, topics },
  { mode: "advanced", page: "SetupWizard", subView: subViews() },
);

// Every rendered link names an existing topic and, when it has one, an existing section.
function expectResolvableLinks(links) {
  expect(links.length).toBeGreaterThan(0);
  for (const link of links) {
    const address = readHelpAddress(link.getAttribute("href"));
    expect(address?.topic, link.getAttribute("href")).toBeTruthy();
    const topic = topics.get(address.topic);
    expect(topic, `missing topic ${address.topic}`).toBeTruthy();
    if (address.anchor) expect(topic.anchors).toContain(address.anchor);
  }
}

describe("setup wizard help (SW-7498)", () => {
  it("points the help icon at the section for the step the wizard shows", async () => {
    await render(wizard());
    expect(subViews()).toEqual(["step=models"]);
    expect(helpIconTarget()).toEqual({ topic: "setup-wizard", anchor: "download-starter-models" });

    await click(buttonByText("Continue"));
    expect(subViews()).toEqual(["step=project"]);
    expect(helpIconTarget()).toEqual({ topic: "setup-wizard", anchor: "create-your-first-project" });
  });

  it("links each step to existing topics, opening them through the shell", async () => {
    await render(wizard());
    const models = helpLinks();
    expectResolvableLinks(models);
    expect(models.map((link) => link.getAttribute("href"))).toEqual(["#help/models-and-downloads", "#help/license-acknowledgment"]);
    await click(models[0]);
    expect(open).toHaveBeenCalledWith({ topic: "models-and-downloads", anchor: null });

    await click(buttonByText("Continue"));
    const project = helpLinks();
    expectResolvableLinks(project);
    expect(project.map((link) => link.getAttribute("href"))).toEqual(["#help/workspaces", "#help/getting-started"]);
  });
});

describe("first workspace help (SW-7498)", () => {
  it("links the gate to the workspaces topic, opening it through the shell", async () => {
    await render(<FirstRunProjectGate onCreate={vi.fn()} onHelp={open} />);
    const links = helpLinks();
    expectResolvableLinks(links);
    expect(links.map((link) => link.getAttribute("href"))).toEqual(["#help/workspaces"]);
    await click(links[0]);
    expect(open).toHaveBeenCalledWith({ topic: "workspaces" });
  });

  it("leaves a modified click on the gate link to the browser", async () => {
    await render(<FirstRunProjectGate onCreate={vi.fn()} onHelp={open} />);
    const modified = new MouseEvent("click", { bubbles: true, cancelable: true, metaKey: true });
    await act(async () => helpLinks()[0].dispatchEvent(modified));
    expect(open).not.toHaveBeenCalled();
    expect(modified.defaultPrevented).toBe(false);
  });
});
