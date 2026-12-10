// SW-7491 (E12) — help integrity. Reads docs/help/ directly and fails when:
//   - an Advanced sidebar page, a Simple screen or a first-run screen has no topic;
//   - a topic id is used twice;
//   - a help link or appliesTo anchor points at a missing topic or anchor;
//   - an app: link names a page that is not in the Advanced sidebar (SW-7492);
//   - a required front-matter field is missing or malformed;
//   - (SW-7493) a literal HelpLink or InfoTip `help` target in app source points at a missing
//     topic or anchor;
//   - (SW-7493) a `*.help.js` sub-view declaration is malformed or names an unknown page, an
//     `appliesTo` sub-view names a value no declaration lists, or a declared sub-view has no
//     claim or its claim points at a missing anchor (the runtime still falls back, E3);
//   - (SW-7493) a computed or forwarded HelpLink / InfoTip use is not in the reviewed list, or a
//     `useHelpSubView` call and the `*.help.js` declarations do not match one to one.
// The build runs the same buildHelpCorpus (vite-plugin-editor-guides.js); this test is what
// names the page that lost its topic. See docs/help/README.md.

import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import { navSections } from "../components/shell/ShellChrome.jsx";
import { SIMPLE_SCREENS } from "../simple/SimpleShell.jsx";
import { HELP_GATE_PAGES, parseHelpLink, resolveHelpTarget } from "./helpContext.js";
import { externalGuideFiles } from "./externalGuides.js";
import { searchHelp } from "./helpSearch.js";
import { readHelpTopicFiles } from "./helpTopicFiles.js";
import {
  declarationsFromModules,
  findHelpTargets,
  findSubViewCalls,
  helpTargetErrors,
  readAppSourceFiles,
  reviewedHelpTargetUses,
  subViewCallErrors,
  subViewErrors,
} from "./helpSourceChecks.js";
import { buildHelpCorpus, GETTING_STARTED_TOPIC, HELP_GROUPS, scanTopicBody } from "./topicFormat.js";
import { REFMOD_HELP_TARGETS } from "../screens/training/refModHelpTargets.js";
import { MODEL_LIBRARY_HELP_TARGETS } from "../components/modelLibraryHelpTargets.js";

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
    const broken = files.map((file) => (file.path === "pages/help.md"
      ? { ...file, text: `${file.text}\n[Nowhere](app:NoSuchPage) and [Settings](app:Settings)\n` }
      : file));
    const { errors } = buildHelpCorpus([...broken, ...external], { appPages: advancedPages });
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

  // SW-7505: a concept is only found from the page where the reader meets it, so every concept
  // topic needs at least one link from a page topic's body.
  it("links every concept topic from at least one page topic", () => {
    const linkedFromPages = new Set(corpus.topics
      .filter((topic) => topic.kind === "page")
      .flatMap((topic) => scanTopicBody(topic.body).links.map((link) => parseHelpLink(link.href)?.topic)));
    const concepts = corpus.topics.filter((topic) => topic.kind === "concept").map((topic) => topic.id);
    expect(concepts.length).toBeGreaterThan(0);
    expect(concepts.filter((id) => !linkedFromPages.has(id))).toEqual([]);
  });

  // SW-7492: the Help topic's own search examples must find the section that explains the
  // control first, not the Help topic that quotes them.
  it("ranks each search example in the Help topic at the section named after it", () => {
    const searchSection = /## Search help\n([\s\S]*?)\n## /.exec(topics.get("help").body)[1];
    const examples = /such as \*\*([^*]+)\*\* or \*\*([^*]+)\*\*/.exec(searchSection.replace(/\s+/g, " ")).slice(1);
    for (const label of examples) {
      const [first] = searchHelp(corpus.topics, label);
      expect(first.topic, label).not.toBe("help");
      expect(first.heading, label).toBe(label);
    }
  });
});

// Help targets the scan cannot check, and places that hand HelpLink or InfoTip on under another
// name, one line per file and component (helpSourceChecks.js reviewedHelpTargetUses). Each entry
// is a reviewed decision: whoever adds one makes sure its targets resolve (with a test of their
// own). The test fails when this list and the source disagree, in either direction.
const REVIEWED_HELP_TARGET_USES = [
  // InfoTip forwards its own `help` prop to HelpLink.
  "src/components/InfoTip.jsx HelpLink computed",
  // The generated option renderers take InfoTip as a parameter; their literal `help` targets are
  // still scanned and checked above.
  "src/optionPanels/structuredRenderers.jsx InfoTip forwarded",
  "src/screens/imageStudio/imageOptionRenderers.jsx InfoTip forwarded",
  // RefModField forwards its `helpTarget` prop; RefModPanel passes the REFMOD_HELP_TARGETS values,
  // which the test below checks.
  "src/components/RefModField.jsx InfoTip computed",
];

describe("help links and sub-views (SW-7493)", () => {
  const source = readAppSourceFiles(resolve(HERE, ".."));
  const targets = source.flatMap(({ path, text }) => findHelpTargets(text, path));
  const calls = source.flatMap(({ path, text }) => findSubViewCalls(text, path));
  const declarations = declarationsFromModules(import.meta.glob("../**/*.help.js", { eager: true }));

  it("points every literal HelpLink and InfoTip help target at an existing topic and anchor", () => {
    expect(helpTargetErrors(targets, topics)).toEqual([]);
  });

  it("lists every computed or forwarded help target use for review", () => {
    expect(reviewedHelpTargetUses(targets)).toEqual([...REVIEWED_HELP_TARGET_USES].sort());
  });

  it("points every RefMod field's help target at an existing topic and anchor (SW-7502)", () => {
    const refModTargets = Object.entries(REFMOD_HELP_TARGETS).map(([field, target]) => {
      const [topic, anchor = null] = target.split("#", 2);
      return { path: "src/screens/training/refModHelpTargets.js", line: field, component: "RefModField", topic, anchor };
    });
    expect(refModTargets.length).toBeGreaterThan(0);
    expect(helpTargetErrors(refModTargets, topics)).toEqual([]);
  });

  it("points each model library dialog's help button at an existing topic and anchor (SW-7505)", () => {
    const dialogTargets = Object.entries(MODEL_LIBRARY_HELP_TARGETS).map(([dialog, target]) => {
      const [topic, anchor = null] = target.split("#", 2);
      return { path: "src/components/modelLibraryHelpTargets.js", line: dialog, component: "Modal", topic, anchor };
    });
    expect(dialogTargets.length).toBeGreaterThan(0);
    expect(helpTargetErrors(dialogTargets, topics)).toEqual([]);
  });

  it("has valid sub-view declarations, each claimed by a topic, and every appliesTo sub-view is declared", () => {
    expect(declarations.map((entry) => entry.source)).toContain("src/screens/settings/settings.help.js#settingsHelp");
    const pages = { advanced: [...advancedPages, ...gatePages], simple: simpleScreens };
    expect(subViewErrors({ declarations, corpus, pages })).toEqual([]);
  });

  it("passes every declaration to useHelpSubView, and only declarations", () => {
    expect(calls.length).toBeGreaterThan(0);
    expect(subViewCallErrors(calls, declarations)).toEqual([]);
  });

  it.each(declarations.flatMap(({ value }) => Object.entries(value.facets).flatMap(([facet, values]) =>
    values.map((item) => [value.mode, value.page, `${facet}=${item}`]))))(
    "opens the claimed section for %s:%s/%s",
    (mode, page, subView) => {
      const target = resolveHelpTarget({ contexts: corpus.contexts, topics }, { mode, page, subView: [subView] });
      const claim = corpus.contexts[`${mode}:${page}/${subView}`];
      expect(claim, `${mode}:${page}/${subView} has no appliesTo claim`).toBeTruthy();
      expect(target).toEqual({ topic: claim.topic, anchor: claim.anchor });
    },
  );
});
