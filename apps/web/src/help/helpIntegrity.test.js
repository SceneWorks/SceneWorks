// SW-7491 (E12) — help integrity. Reads docs/help/ directly and fails when:
//   - an Advanced sidebar page, a Simple screen or a first-run screen has no topic;
//   - a topic id is used twice;
//   - a help link or appliesTo anchor points at a missing topic or anchor;
//   - an app: link names a page that is not in the Advanced sidebar (SW-7492);
//   - a required front-matter field is missing or malformed;
//   - (SW-7493) a literal HelpLink or InfoTip `help` target in app source points at a missing
//     topic or anchor;
//   - (SW-7493) a `*.help.js` sub-view declaration is malformed or names an unknown page, an
//     `appliesTo` sub-view names a value no declaration lists, or a declared sub-view's mapping
//     points at a missing anchor. A declared sub-view with no mapping is fine: it falls back.
// The build runs the same buildHelpCorpus (vite-plugin-editor-guides.js); this test is what
// names the page that lost its topic. See docs/help/README.md.

import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import { navSections } from "../components/shell/ShellChrome.jsx";
import { SIMPLE_SCREENS } from "../simple/SimpleShell.jsx";
import { HELP_GATE_PAGES, resolveHelpTarget } from "./helpContext.js";
import { externalGuideFiles } from "./externalGuides.js";
import { readHelpTopicFiles } from "./helpTopicFiles.js";
import { declarationsFromModules, findHelpTargets, helpTargetErrors, readAppSourceFiles, subViewErrors } from "./helpSourceChecks.js";
import { buildHelpCorpus, GETTING_STARTED_TOPIC, HELP_GROUPS } from "./topicFormat.js";

const HERE = dirname(fileURLToPath(import.meta.url));
const HELP_ROOT = resolve(HERE, "../../../../docs/help");
const advancedPages = navSections.flatMap((section) => section.items.map((item) => item.id));
const files = readHelpTopicFiles(HELP_ROOT);
// The repository guides that are also topics (SW-7494), with their sidecar metadata.
const external = externalGuideFiles(resolve(HELP_ROOT, ".."), HELP_ROOT).files;
// `app:<page>` links (SW-7492) may only name an Advanced sidebar page.
const corpus = buildHelpCorpus([...files, ...external], { appPages: advancedPages });
const topics = new Map(corpus.topics.map((topic) => [topic.id, topic]));

const simpleScreens = SIMPLE_SCREENS.flatMap((group) => group.items.map((item) => item.id));
const gatePages = Object.values(HELP_GATE_PAGES);

describe("help integrity (SW-7491)", () => {
  it("has a valid topic corpus: front matter, unique ids, links and anchors", () => {
    expect(files.length).toBeGreaterThan(0);
    expect(corpus.errors).toEqual([]);
  });

  it("fails on an app: link to a page that is not in the sidebar", () => {
    const broken = [...files, ...external].map((file) => (file.path === "pages/help.md"
      ? { ...file, text: `${file.text}\n[Nowhere](app:NoSuchPage) and [Settings](app:Settings)\n` }
      : file));
    const { errors } = buildHelpCorpus(broken, { appPages: advancedPages });
    expect(errors).toHaveLength(1);
    expect(errors[0]).toMatch(/docs\/help\/pages\/help\.md:\d+: app link "app:NoSuchPage" points at unknown page "NoSuchPage"/);
  });

  it.each([
    ...advancedPages.map((page) => ["advanced", page]),
    ...gatePages.map((page) => ["advanced", page]),
  ])("opens a page topic for %s:%s", (mode, page) => {
    const target = resolveHelpTarget({ contexts: corpus.contexts, topics }, { mode, page });
    expect(target.topic, `${mode}:${page} has no topic — claim it in a topic's appliesTo`).not.toBeNull();
    expect(topics.get(target.topic).body.trim().length).toBeGreaterThan(200);
  });

  it.each(simpleScreens)("opens the Simple UI section of a shared topic for simple:%s", (screen) => {
    const target = resolveHelpTarget({ contexts: corpus.contexts, topics }, { mode: "simple", page: screen });
    expect(target.topic, `simple:${screen} has no topic — claim it in a topic's appliesTo`).not.toBeNull();
    expect(target.anchor).toBe("simple-ui");
  });

  it("covers every page, in the Help home groups, with the Getting started entry", () => {
    // Every Advanced page claims a topic explicitly, so a Simple-only claim can never satisfy it.
    for (const page of [...advancedPages, ...gatePages]) expect(corpus.contexts[`advanced:${page}`], page).toBeTruthy();
    expect(topics.get(GETTING_STARTED_TOPIC)?.group).toBe("getting-started");
    for (const group of HELP_GROUPS) {
      expect(corpus.topics.some((topic) => topic.group === group.folder), group.label).toBe(true);
    }
  });
});

describe("help links and sub-views (SW-7493)", () => {
  const targets = readAppSourceFiles(resolve(HERE, "..")).flatMap(({ path, text }) => findHelpTargets(text, path));
  const declarations = declarationsFromModules(import.meta.glob("../**/*.help.js", { eager: true }));

  it("points every literal HelpLink and InfoTip help target at an existing topic and anchor", () => {
    // The scan reaches app source: InfoTip forwards its own (computed) target to HelpLink.
    expect(targets.some((target) => target.path === "src/components/InfoTip.jsx" && target.computed)).toBe(true);
    expect(helpTargetErrors(targets, topics)).toEqual([]);
  });

  it("has valid sub-view declarations, and every appliesTo sub-view is declared", () => {
    expect(declarations.map((entry) => entry.source)).toContain("src/screens/settings/settings.help.js#settingsHelp");
    const pages = { advanced: [...advancedPages, ...gatePages], simple: simpleScreens };
    expect(subViewErrors({ declarations, corpus, pages })).toEqual([]);
  });

  it.each(declarations.flatMap(({ value }) => Object.entries(value.facets).flatMap(([facet, values]) =>
    values.map((item) => [value.mode, value.page, `${facet}=${item}`]))))(
    "resolves %s:%s/%s to a topic section or falls back to the page topic",
    (mode, page, subView) => {
      const target = resolveHelpTarget({ contexts: corpus.contexts, topics }, { mode, page, subView: [subView] });
      const claim = corpus.contexts[`${mode}:${page}/${subView}`];
      const fallback = resolveHelpTarget({ contexts: corpus.contexts, topics }, { mode, page });
      expect(target).toEqual(claim ? { topic: claim.topic, anchor: claim.anchor } : fallback);
      expect(target.topic).not.toBeNull();
    },
  );
});
