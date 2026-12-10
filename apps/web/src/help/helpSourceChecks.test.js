// SW-7493 (E12) — each failure mode of the source-side help integrity checks, on fixtures.
// helpIntegrity.test.js runs the same checks over the real source and docs/help.

import { describe, expect, it } from "vitest";
import {
  declarationsFromModules,
  findHelpTargets,
  findSubViewCalls,
  helpTargetErrors,
  reviewedHelpTargetUses,
  subViewCallErrors,
  subViewErrors,
} from "./helpSourceChecks.js";
import { buildHelpCorpus } from "./topicFormat.js";

const topicFile = (appliesTo, body = "## Crop\n\nText.\n\n## Move\n\nText.\n\n## Simple UI\n\nText.\n") => ({
  path: "pages/studio.md",
  text: `---\nid: studio\ntitle: Studio\nkind: page\nsummary: A page.\nkeywords: [studio]\nrelated: []\nappliesTo:\n${appliesTo.map((entry) => `  - ${entry}`).join("\n")}\n---\n\n${body}`,
});
const pages = { advanced: ["Studio"], simple: ["studio"] };
const declaration = { mode: "advanced", page: "Studio", facets: { tool: ["crop", "move"] } };
const declared = [{ source: "src/screens/studio.help.js#studioHelp", value: declaration }];
const claimed = ["advanced:Studio", "advanced:Studio/tool=crop#crop", "advanced:Studio/tool=move#move"];

describe("findHelpTargets", () => {
  it("reads literal HelpLink and InfoTip targets with their lines", () => {
    const source = [
      "const a = <HelpLink topic=\"studio\" anchor=\"crop\">Crop</HelpLink>;",
      "const b = <HelpLink onClick={() => x > 1} topic={'studio'} />;",
      "const c = <InfoTip help=\"studio#crop\" label=\"About\">Text</InfoTip>;",
      "const d = <InfoTip label=\"No help\">Text</InfoTip>;",
      "const e = <HelpLink topic={dynamicTopic} />;",
      "// <HelpLink topic=\"comment-only\" />",
      "{/* <InfoTip help=\"also-comment\">x</InfoTip> */}",
    ].join("\n");
    expect(findHelpTargets(source, "src/x.jsx")).toEqual([
      { path: "src/x.jsx", line: 1, component: "HelpLink", topic: "studio", anchor: "crop" },
      { path: "src/x.jsx", line: 2, component: "HelpLink", topic: "studio", anchor: null },
      { path: "src/x.jsx", line: 3, component: "InfoTip", topic: "studio", anchor: "crop" },
      { path: "src/x.jsx", line: 5, component: "HelpLink", computed: true },
    ]);
  });

  it("never reads a target out of another attribute's value", () => {
    const source = "<InfoTip title='x help=\"fake#one\"' label=\"a topic='fake'\">t</InfoTip><HelpLink title='topic=\"fake\"' topic=\"studio\" />";
    expect(findHelpTargets(source, "src/x.jsx")).toEqual([
      { path: "src/x.jsx", line: 1, component: "HelpLink", topic: "studio", anchor: null },
    ]);
  });

  it("marks spread props, renamed imports and forwarded components for review", () => {
    const source = [
      "import { InfoTip as Tip } from \"../components/InfoTip.jsx\";",
      "import { HelpLink } from \"../help/HelpLink.jsx\";",
      "const a = <InfoTip {...props}>t</InfoTip>;",
      "const b = <Tip help=\"studio#crop\">t</Tip>;",
      "const c = makeRenderer(Tip);",
      "const d = <Parts.HelpLink topic=\"x\" />;",
      "const e = <HelpLink {...link} />;",
    ].join("\n");
    const targets = findHelpTargets(source, "src/x.jsx");
    expect(targets).toEqual([
      { path: "src/x.jsx", line: 3, component: "InfoTip", computed: true },
      { path: "src/x.jsx", line: 4, component: "InfoTip", topic: "studio", anchor: "crop" },
      { path: "src/x.jsx", line: 5, component: "InfoTip", forwarded: true },
      { path: "src/x.jsx", line: 6, component: "HelpLink", forwarded: true },
      { path: "src/x.jsx", line: 7, component: "HelpLink", computed: true },
    ]);
    expect(reviewedHelpTargetUses(targets)).toEqual(["src/x.jsx HelpLink computed", "src/x.jsx HelpLink forwarded", "src/x.jsx InfoTip computed", "src/x.jsx InfoTip forwarded"]);
  });

  it("does not count the component's own definition as a forward", () => {
    expect(findHelpTargets("export function InfoTip({ help }) { return <HelpLink topic={help} />; }", "src/components/InfoTip.jsx")).toEqual([
      { path: "src/components/InfoTip.jsx", line: 1, component: "HelpLink", computed: true },
    ]);
  });
});

describe("findSubViewCalls and subViewCallErrors", () => {
  const page = (body) => [
    "import { useHelpSubView } from \"../help/useHelpSubView.js\";",
    "import { studioHelp } from \"./studio.help.js\";",
    "import { notHelp } from \"./other.js\";",
    body,
  ].join("\n");

  it("ties each call to the declaration it imports", () => {
    const calls = findSubViewCalls(page("useHelpSubView(studioHelp, { tool });"), "src/screens/Studio.jsx");
    expect(calls).toEqual([{ path: "src/screens/Studio.jsx", line: 4, declaration: "src/screens/studio.help.js#studioHelp" }]);
    expect(subViewCallErrors(calls, declared)).toEqual([]);
  });

  it("fails a call that passes anything but an imported *.help.js declaration", () => {
    expect(subViewCallErrors(findSubViewCalls(page("useHelpSubView({ mode: \"advanced\" }, f);"), "src/screens/Studio.jsx"), [])[0])
      .toMatch(/src\/screens\/Studio\.jsx:4: useHelpSubView must be passed a declaration imported from a \*\.help\.js file/);
    expect(subViewCallErrors(findSubViewCalls(page("useHelpSubView(notHelp, f);"), "src/screens/Studio.jsx"), [])[0])
      .toMatch(/not "notHelp"/);
    expect(subViewCallErrors(findSubViewCalls(page("useHelpSubView(studioHelp, f);"), "src/screens/Studio.jsx"), [])[0])
      .toMatch(/is passed src\/screens\/studio\.help\.js#studioHelp, which is not a \*\.help\.js declaration/);
  });

  it("fails a declaration no call passes", () => {
    expect(subViewCallErrors([], declared)).toEqual(["src/screens/studio.help.js#studioHelp: declared but never passed to useHelpSubView, so the help icon cannot report it"]);
  });

  it("ignores the hook's own definition and comments", () => {
    expect(findSubViewCalls("// useHelpSubView(x, y)\nexport function useHelpSubView(declaration, facets) {}", "src/help/useHelpSubView.js")).toEqual([]);
  });
});

describe("helpTargetErrors", () => {
  const { topics } = buildHelpCorpus([topicFile(["advanced:Studio"])]);
  const byId = new Map(topics.map((topic) => [topic.id, topic]));
  const check = (source) => helpTargetErrors(findHelpTargets(source, "src/x.jsx"), byId);

  it("passes targets that exist and skips computed ones", () => {
    expect(check("<HelpLink topic=\"studio\" anchor=\"crop\" /><InfoTip help=\"studio\">t</InfoTip><HelpLink topic={t} />")).toEqual([]);
  });

  it("fails a HelpLink to a missing topic or anchor", () => {
    expect(check("<HelpLink topic=\"nope\" />")).toEqual(["src/x.jsx:1: HelpLink target \"nope\" points at missing topic \"nope\""]);
    expect(check("<HelpLink topic=\"studio\" anchor=\"zoom\" />")).toEqual(["src/x.jsx:1: HelpLink target \"studio#zoom\" points at missing anchor \"zoom\" in \"studio\""]);
  });

  it("fails an InfoTip help target to a missing topic or anchor", () => {
    expect(check("\n<InfoTip help=\"gone#crop\">t</InfoTip>")).toEqual(["src/x.jsx:2: InfoTip target \"gone#crop\" points at missing topic \"gone\""]);
    expect(check("<InfoTip help=\"studio#zoom\">t</InfoTip>")).toEqual(["src/x.jsx:1: InfoTip target \"studio#zoom\" points at missing anchor \"zoom\" in \"studio\""]);
  });
});

describe("subViewErrors", () => {
  const errorsFor = (appliesTo, declarations = declared, body) => {
    const corpus = buildHelpCorpus([topicFile(appliesTo, body)]);
    return { corpus: corpus.errors, subViews: subViewErrors({ declarations, corpus, pages }) };
  };

  it("passes when every declared sub-view is claimed at an existing anchor", () => {
    expect(errorsFor(claimed)).toEqual({ corpus: [], subViews: [] });
  });

  it("fails a declared sub-view with no claim (Help still falls back at runtime)", () => {
    expect(errorsFor(["advanced:Studio", "advanced:Studio/tool=crop#crop"]).subViews).toEqual([
      "src/screens/studio.help.js#studioHelp: sub-view advanced:Studio/tool=move has no help section; claim it in a topic's appliesTo (\"advanced:Studio/tool=move#<anchor>\")",
    ]);
  });

  it("fails a mapping that names a sub-view value no page declares", () => {
    const { subViews } = errorsFor([...claimed, "advanced:Studio/tool=lasso#crop"]);
    expect(subViews).toEqual(["docs/help/pages/studio.md: appliesTo \"advanced:Studio/tool=lasso#crop\" names sub-view tool=lasso, which no *.help.js declaration lists for advanced:Studio"]);
    expect(errorsFor([...claimed, "advanced:Studio/view=crop"]).subViews[0]).toMatch(/names sub-view view=crop/);
    expect(errorsFor([...claimed, "advanced:Studio/crop"]).subViews[0]).toMatch(/sub-view must be <facet>=<value>/);
    expect(errorsFor([...claimed, "simple:studio/tool=crop"]).subViews[0]).toMatch(/no \*\.help\.js declaration lists for simple:studio/);
  });

  it("fails a declared sub-view whose mapping points at a missing anchor", () => {
    const { corpus, subViews } = errorsFor(["advanced:Studio", "advanced:Studio/tool=crop#crop", "advanced:Studio/tool=move#zoom"]);
    expect(subViews).toEqual(["src/screens/studio.help.js#studioHelp: advanced:Studio/tool=move maps to missing anchor \"zoom\" in \"studio\""]);
    expect(corpus[0]).toMatch(/names an anchor this topic does not have/);
  });

  it("fails a malformed, misplaced or duplicate declaration", () => {
    const check = (value, extra = []) => errorsFor(["advanced:Studio"], [{ source: "s#d", value }, ...extra]).subViews;
    expect(check({ mode: "advanced", page: "Studio" })).toEqual(["s#d: a *.help.js export must be { mode, page, facets: { <facet>: [<value>, …] } }"]);
    expect(check({ mode: "desktop", page: "Studio", facets: { tool: ["crop"] } })[0]).toMatch(/mode "desktop" must be one of/);
    expect(check({ mode: "advanced", page: "Nowhere", facets: { tool: ["crop"] } })).toContain("s#d: page \"Nowhere\" is not a page id in the advanced UI");
    expect(check({ mode: "advanced", page: "Studio", facets: {} })).toEqual(["s#d: facets is empty"]);
    expect(check({ mode: "advanced", page: "Studio", facets: { tool: [] } })).toEqual(["s#d: facet \"tool\" needs a non-empty list of values"]);
    expect(check({ mode: "advanced", page: "Studio", facets: { tool: ["crop", "crop"] } })).toContain("s#d: facet \"tool\" lists a value twice");
    expect(check({ mode: "advanced", page: "Studio", facets: { tool: ["a b"] } })).toContainEqual(expect.stringMatching(/tool value "a b" must be a string/));
    expect(check(declaration, declared)).toContain("src/screens/studio.help.js#studioHelp: advanced:Studio is already declared in s#d");
  });
});

describe("declarationsFromModules", () => {
  it("names every export of every *.help.js module", () => {
    expect(declarationsFromModules({ "../screens/studio.help.js": { studioHelp: declaration, other: 1 } })).toEqual([
      { source: "src/screens/studio.help.js#studioHelp", value: declaration },
      { source: "src/screens/studio.help.js#other", value: 1 },
    ]);
  });
});
