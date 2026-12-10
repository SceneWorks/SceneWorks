// Test support for page sub-view wiring (SW-7501): a stand-in shell that collects the
// `useHelpSubView` reports, and the topic and anchor the top-bar help icon would open for them,
// resolved against the real docs/help corpus. Mirrors src/help/helpLinks.test.jsx.
import React from "react";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { navSections } from "../components/shell/ShellChrome.jsx";
import { externalGuideFiles } from "../help/externalGuides.js";
import { HelpActionsContext, useHelpActions } from "../help/helpActions.js";
import { resolveHelpTarget } from "../help/helpContext.js";
import { readHelpTopicFiles } from "../help/helpTopicFiles.js";
import { buildHelpCorpus } from "../help/topicFormat.js";
import { reportedSubViews } from "../help/useHelpSubView.js";

const HELP_ROOT = resolve(dirname(fileURLToPath(import.meta.url)), "../../../../docs/help");
let corpus = null;
function helpCorpus() {
  if (!corpus) {
    const files = readHelpTopicFiles(HELP_ROOT);
    const external = externalGuideFiles(resolve(HELP_ROOT, ".."), HELP_ROOT).files;
    const appPages = navSections.flatMap((section) => section.items.map((item) => item.id));
    corpus = buildHelpCorpus([...files, ...external], { appPages });
  }
  return corpus;
}

let shell = null;
export function HelpShell({ children }) {
  shell = useHelpActions(() => {});
  return <HelpActionsContext.Provider value={shell}>{children}</HelpActionsContext.Provider>;
}

// The `{ topic, anchor }` the help icon opens for `mode` and `page` with the current reports.
export function helpTargetFor(mode, page) {
  const subView = reportedSubViews({ mode, page, reports: [...(shell?.reports ?? [])] });
  return resolveHelpTarget(helpCorpus(), { mode, page, subView });
}
