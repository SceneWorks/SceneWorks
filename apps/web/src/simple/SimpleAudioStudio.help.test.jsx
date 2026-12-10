// SW-7501 — on the Simple Audio screen the top-bar help icon opens the Simple UI subsection for the
// active tab. Reads the target the shell would open from the real docs/help corpus.
import React, { act } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { click, mountRoot, settle, unmountRoot } from "../testUtils/dom.js";
import { HelpActionsContext } from "../help/helpActions.js";
import { helpIconTarget, testHelpActions } from "../testUtils/helpTarget.js";

let helpActions;
const HelpShell = ({ children }) => <HelpActionsContext.Provider value={helpActions}>{children}</HelpActionsContext.Provider>;
import { AppContext } from "../context/AppContext.js";
import { SimpleUiContext } from "./SimpleUiContext.js";
import { createStudioStateStore } from "./useStudioState.js";
import { SimpleAudioStudio } from "./SimpleAudioStudio.jsx";

const target = () => helpIconTarget(helpActions, "simple", "audio");

describe("Simple Audio help sub-views (SW-7501)", () => {
  let container;
  let root;
  beforeEach(() => {
    globalThis.IS_REACT_ACT_ENVIRONMENT = true;
    helpActions = testHelpActions();
    ({ container, root } = mountRoot());
  });
  afterEach(async () => {
    await unmountRoot(root, container);
  });

  it("opens the subsection for the active tab", async () => {
    const ui = { studioState: createStudioStateStore(), breakpoint: "desktop", openSheet: vi.fn(), closeSheet: vi.fn(), toast: vi.fn() };
    await act(async () =>
      root.render(
        <HelpShell>
          <AppContext.Provider value={{ audioModels: [], models: [], activeProject: { id: "project-1" } }}>
            <SimpleUiContext.Provider value={ui}>
              <SimpleAudioStudio />
            </SimpleUiContext.Provider>
          </AppContext.Provider>
        </HelpShell>,
      ),
    );
    await settle();
    expect(target()).toEqual({ topic: "audio-studio", anchor: "simple-music-tab" });
    for (const [label, anchor] of [["Speech", "simple-speech-tab"], ["SFX", "simple-sfx-tab"], ["Music", "simple-music-tab"]]) {
      await click([...container.querySelectorAll('[role="tab"]')].find((tab) => tab.textContent.trim() === label));
      expect(target(), label).toEqual({ topic: "audio-studio", anchor });
    }
  });
});
