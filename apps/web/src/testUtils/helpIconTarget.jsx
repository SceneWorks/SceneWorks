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

// Page tests for the help icon (SW-7500): render a page inside a stand-in shell, then resolve the
// icon's target from what the page reported, against the real docs/help corpus, the way Help does.
const HELP_ROOT = resolve(dirname(fileURLToPath(import.meta.url)), "../../../../docs/help");
const advancedPages = navSections.flatMap((section) => section.items.map((item) => item.id));
const corpus = buildHelpCorpus(
  [...readHelpTopicFiles(HELP_ROOT), ...externalGuideFiles(resolve(HELP_ROOT, ".."), HELP_ROOT).files],
  { appPages: advancedPages },
);
const topics = new Map(corpus.topics.map((topic) => [topic.id, topic]));

export function createHelpShell() {
  const state = { actions: null, opened: [] };
  function HelpShell({ children }) {
    state.actions = useHelpActions((target) => state.opened.push(target));
    return <HelpActionsContext.Provider value={state.actions}>{children}</HelpActionsContext.Provider>;
  }
  // The sub-views the page reports now, most specific first.
  const subViews = (mode, page) => reportedSubViews({ mode, page, reports: [...state.actions.reports] });
  // The section the top-bar help icon would open now.
  const iconTarget = (mode, page) => resolveHelpTarget({ contexts: corpus.contexts, topics }, { mode, page, subView: subViews(mode, page) });
  // Help opening over the page, as App's enterHelp does: the page's reports are kept for the way
  // back (useRestoredSubView). Render the page again afterwards to come back to it.
  const leaveForHelp = () => {
    state.actions.returning.current = { screen: "page", reports: [...state.actions.reports], used: new Set() };
  };
  return { HelpShell, iconTarget, leaveForHelp, subViews, opened: state.opened };
}
