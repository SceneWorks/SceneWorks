// SW-7491 — the help context grammar and resolver: sub-view -> page -> Help home, never a
// missing topic or anchor; and the one shared heading-anchor rule.

import { describe, expect, it } from "vitest";
import { guideSlug } from "../components/RefModGuide.jsx";
import { helpContextKey, helpHref, parseAppliesTo, parseHelpLink, resolveHelpTarget } from "./helpContext.js";
import { headingAnchor, helpAnchorId, helpSlug } from "./helpSlug.js";

const topics = new Map([
  ["image-studio", { id: "image-studio", anchors: ["modes", "edit", "simple-ui"] }],
  ["loras", { id: "loras", anchors: ["attach"] }],
]);
const contexts = {
  "advanced:Image": { topic: "image-studio", anchor: null },
  "advanced:Image/mode=edit_image": { topic: "image-studio", anchor: "edit" },
  "advanced:Image/tab=loras": { topic: "loras", anchor: "attach" },
  "simple:image": { topic: "image-studio", anchor: "simple-ui" },
  "advanced:Stale": { topic: "removed-topic", anchor: null },
  "advanced:Drifted": { topic: "image-studio", anchor: "gone" },
};
const index = { contexts, topics };

describe("help context keys (SW-7491)", () => {
  it("builds and parses the <mode>:<page>[/<subView>][#<anchor>] grammar", () => {
    expect(helpContextKey({ mode: "advanced", page: "Image" })).toBe("advanced:Image");
    expect(helpContextKey({ mode: "advanced", page: "Image", subView: "mode=edit_image" })).toBe("advanced:Image/mode=edit_image");
    expect(parseAppliesTo("simple:image#simple-ui")).toEqual({
      key: "simple:image", mode: "simple", page: "image", subView: null, anchor: "simple-ui",
    });
    expect(parseAppliesTo("advanced:Image/mode=edit_image#edit")).toEqual({
      key: "advanced:Image/mode=edit_image", mode: "advanced", page: "Image", subView: "mode=edit_image", anchor: "edit",
    });
    for (const bad of ["Image", "desktop:Image", "advanced:", "advanced:Image/", "advanced:Image#", "advanced:Image extra"]) {
      expect(parseAppliesTo(bad), bad).toBeNull();
    }
  });

  it("parses help links and builds their address", () => {
    expect(parseHelpLink("help:loras")).toEqual({ topic: "loras", anchor: null });
    expect(parseHelpLink("help:models#quant-tier")).toEqual({ topic: "models", anchor: "quant-tier" });
    expect(parseHelpLink("help:#simple-ui")).toEqual({ topic: "", anchor: "simple-ui" });
    expect(parseHelpLink("#simple-ui")).toEqual({ topic: "", anchor: "simple-ui" });
    expect(parseHelpLink("https://example.com")).toBeNull();
    expect(parseHelpLink("help:Bad_Id")).toBeNull();
    expect(helpHref("models", "quant-tier")).toBe("#help/models/quant-tier");
    expect(helpHref("models")).toBe("#help/models");
  });
});

describe("resolveHelpTarget (SW-7491)", () => {
  it("opens the most specific claim: sub-view, then page, then Help home", () => {
    expect(resolveHelpTarget(index, { mode: "advanced", page: "Image", subView: "mode=edit_image" })).toEqual({ topic: "image-studio", anchor: "edit" });
    expect(resolveHelpTarget(index, { mode: "advanced", page: "Image", subView: "mode=character_image" })).toEqual({ topic: "image-studio", anchor: null });
    expect(resolveHelpTarget(index, { mode: "advanced", page: "Image" })).toEqual({ topic: "image-studio", anchor: null });
    expect(resolveHelpTarget(index, { mode: "advanced", page: "Queue" })).toEqual({ topic: null, anchor: null });
  });

  it("tries a list of sub-views most specific first", () => {
    expect(resolveHelpTarget(index, { mode: "advanced", page: "Image", subView: ["tab=loras", "mode=edit_image"] })).toEqual({ topic: "loras", anchor: "attach" });
    expect(resolveHelpTarget(index, { mode: "advanced", page: "Image", subView: ["tab=sampling", "mode=edit_image"] })).toEqual({ topic: "image-studio", anchor: "edit" });
  });

  it("opens the Simple UI section for a Simple screen", () => {
    expect(resolveHelpTarget(index, { mode: "simple", page: "image" })).toEqual({ topic: "image-studio", anchor: "simple-ui" });
    // Simple never borrows an Advanced claim.
    expect(resolveHelpTarget(index, { mode: "simple", page: "Image" })).toEqual({ topic: null, anchor: null });
  });

  it("never opens a missing topic or anchor", () => {
    expect(resolveHelpTarget(index, { mode: "advanced", page: "Stale" })).toEqual({ topic: null, anchor: null });
    expect(resolveHelpTarget(index, { mode: "advanced", page: "Drifted" })).toEqual({ topic: "image-studio", anchor: null });
    expect(resolveHelpTarget(index, {})).toEqual({ topic: null, anchor: null });
    expect(resolveHelpTarget({ contexts: {}, topics: [] }, { mode: "advanced", page: "Image" })).toEqual({ topic: null, anchor: null });
  });
});

describe("help anchors (SW-7491)", () => {
  it("slugs headings the way GitHub anchors them, with one shared rule", () => {
    expect(helpSlug("Model & output")).toBe("model--output");
    expect(helpSlug("Quant tier")).toBe("quant-tier");
    expect(helpSlug("1. Set up")).toBe("1-set-up");
    expect(headingAnchor("Use [LoRAs](help:loras) here")).toBe("use-loras-here");
    expect(helpAnchorId("quant-tier")).toBe("help-quant-tier");
    // The RefMod guide uses the same function, so its anchors cannot drift from help's.
    expect(guideSlug).toBe(helpSlug);
  });
});
