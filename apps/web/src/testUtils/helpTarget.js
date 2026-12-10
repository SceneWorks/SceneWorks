// Test support (SW-7502): what the top-bar help icon would open for a page, from the sub-views
// its components reported, resolved against the real docs/help corpus. Render the page inside
// `<HelpActionsContext.Provider value={helpActions}>` with `helpActions = testHelpActions()`.
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { externalGuideFiles } from "../help/externalGuides.js";
import { resolveHelpTarget } from "../help/helpContext.js";
import { readHelpTopicFiles } from "../help/helpTopicFiles.js";
import { buildHelpCorpus } from "../help/topicFormat.js";
import { reportedSubViews } from "../help/useHelpSubView.js";

const HELP_ROOT = resolve(dirname(fileURLToPath(import.meta.url)), "../../../../docs/help");
let corpus = null;

function helpCorpus() {
  if (!corpus) {
    const files = [...readHelpTopicFiles(HELP_ROOT), ...externalGuideFiles(resolve(HELP_ROOT, ".."), HELP_ROOT).files];
    const built = buildHelpCorpus(files);
    corpus = { contexts: built.contexts, topics: new Map(built.topics.map((topic) => [topic.id, topic])) };
  }
  return corpus;
}

export function testHelpActions() {
  return { open: () => {}, reports: new Set() };
}

// `{ topic, anchor }` the help icon opens on `mode:page` with these reports.
export function helpIconTarget(helpActions, mode, page) {
  const subView = reportedSubViews({ mode, page, reports: [...helpActions.reports] });
  return resolveHelpTarget(helpCorpus(), { mode, page, subView });
}
