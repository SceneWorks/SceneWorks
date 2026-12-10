// SW-7493 (E12) — each failure mode of the source-side help integrity checks, on fixtures.
// helpIntegrity.test.js runs the same checks over the real source and docs/help.

import { describe, expect, it } from "vitest";
import { declarationsFromModules, findHelpTargets, helpTargetErrors, subViewErrors } from "./helpSourceChecks.js";
import { buildHelpCorpus } from "./topicFormat.js";

const topicFile = (appliesTo, body = "## Crop\n\nText.\n\n## Simple UI\n\nText.\n") => ({
  path: "pages/studio.md",
  text: `---\nid: studio\ntitle: Studio\nkind: page\nsummary: A page.\nkeywords: [studio]\nrelated: []\nappliesTo:\n${appliesTo.map((entry) => `  - ${entry}`).join("\n")}\n---\n\n${body}`,
});
const pages = { advanced: ["Studio"], simple: ["studio"] };
const declaration = { mode: "advanced", page: "Studio", facets: { tool: ["crop", "move"] } };
const declared = [{ source: "src/screens/studio.help.js#studioHelp", value: declaration }];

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

  it("passes a mapped declared sub-view and an unmapped one (it falls back)", () => {
    expect(errorsFor(["advanced:Studio", "advanced:Studio/tool=crop#crop"])).toEqual({ corpus: [], subViews: [] });
  });

  it("fails a mapping that names a sub-view value no page declares", () => {
    const { subViews } = errorsFor(["advanced:Studio", "advanced:Studio/tool=lasso#crop"]);
    expect(subViews).toEqual(["docs/help/pages/studio.md: appliesTo \"advanced:Studio/tool=lasso#crop\" names sub-view tool=lasso, which no *.help.js declaration lists for advanced:Studio"]);
    expect(errorsFor(["advanced:Studio/view=crop"]).subViews[0]).toMatch(/names sub-view view=crop/);
    expect(errorsFor(["advanced:Studio/crop"]).subViews[0]).toMatch(/sub-view must be <facet>=<value>/);
    expect(errorsFor(["simple:studio/tool=crop"]).subViews[0]).toMatch(/no \*\.help\.js declaration lists for simple:studio/);
  });

  it("fails a declared sub-view whose mapping points at a missing anchor", () => {
    const { corpus, subViews } = errorsFor(["advanced:Studio", "advanced:Studio/tool=move#move"]);
    expect(subViews).toEqual(["src/screens/studio.help.js#studioHelp: advanced:Studio/tool=move maps to missing anchor \"move\" in \"studio\""]);
    expect(corpus[0]).toMatch(/names an anchor this topic does not have/);
  });

  it("fails a malformed, misplaced or duplicate declaration", () => {
    const check = (value, extra = []) => errorsFor(["advanced:Studio"], [{ source: "s#d", value }, ...extra]).subViews;
    expect(check({ mode: "advanced", page: "Studio" })).toEqual(["s#d: a *.help.js export must be { mode, page, facets: { <facet>: [<value>, …] } }"]);
    expect(check({ mode: "desktop", page: "Studio", facets: { tool: ["crop"] } })[0]).toMatch(/mode "desktop" must be one of/);
    expect(check({ mode: "advanced", page: "Nowhere", facets: { tool: ["crop"] } })).toEqual(["s#d: page \"Nowhere\" is not a page id in the advanced UI"]);
    expect(check({ mode: "advanced", page: "Studio", facets: {} })).toEqual(["s#d: facets is empty"]);
    expect(check({ mode: "advanced", page: "Studio", facets: { tool: [] } })).toEqual(["s#d: facet \"tool\" needs a non-empty list of values"]);
    expect(check({ mode: "advanced", page: "Studio", facets: { tool: ["crop", "crop"] } })).toEqual(["s#d: facet \"tool\" lists a value twice"]);
    expect(check({ mode: "advanced", page: "Studio", facets: { tool: ["a b"] } })[0]).toMatch(/tool value "a b" must be a string/);
    expect(check(declaration, declared)).toEqual(["src/screens/studio.help.js#studioHelp: advanced:Studio is already declared in s#d"]);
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
