// The asset detail shows the prompt a model's enhancer actually encoded (worker-owned
// `promptEnhancement` fact): a collapsed caption for an enhanced image, the reason for a fallback,
// and nothing for an image that was never enhanced.
import React, { act } from "react";
import { createRoot } from "react-dom/client";
import { afterEach, describe, expect, it } from "vitest";
import { EnhancedPromptDetail } from "./assetPanels.jsx";

globalThis.IS_REACT_ACT_ENVIRONMENT = true;
let root, host;
afterEach(() => { act(() => root?.unmount()); host?.remove(); root = host = undefined; });
function render(fact) {
  host = document.createElement("div");
  document.body.append(host);
  root = createRoot(host);
  act(() => root.render(<EnhancedPromptDetail asset={{ recipe: { prompt: "a red fox", rawAdapterSettings: fact ? { promptEnhancement: fact } : {} } }} />));
  return host;
}

describe("EnhancedPromptDetail", () => {
  it("shows an enhanced caption, marking a replayed one", () => {
    const caption = "A photograph of a red fox in fresh snow at dawn.";
    expect(render({ outcome: "enhanced", originalPrompt: "a red fox", effectivePrompt: caption, mode: "moss_caption" }).querySelector("details").textContent)
      .toBe(`Enhanced prompt${caption}`);
    act(() => root.unmount()); host.remove();
    expect(render({ outcome: "enhanced", originalPrompt: "a red fox", effectivePrompt: caption, mode: "moss_recorded_caption" }).querySelector("summary").textContent)
      .toBe("Enhanced prompt (replayed)");
  });

  it("explains a fallback and renders nothing without a fact", () => {
    expect(render({ outcome: "fallback", originalPrompt: "a red fox", effectivePrompt: "a red fox", fallbackReason: "moss_enhancer_empty_caption" }).textContent)
      .toBe("Prompt enhancement fell back to the original prompt (moss_enhancer_empty_caption).");
    act(() => root.unmount()); host.remove();
    expect(render(null).textContent).toBe("");
  });
});
