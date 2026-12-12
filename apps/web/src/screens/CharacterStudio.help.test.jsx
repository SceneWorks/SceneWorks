// SW-7501 — the top-bar help icon follows the Characters sub-view: the active tab, the open
// archived list, and an open likeness comparison on the visible Assets tab. Reads the target the
// shell would open from the real docs/help corpus.
import React, { act } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { mountRoot, settle, unmountRoot } from "../testUtils/dom.js";
import { HelpActionsContext } from "../help/helpActions.js";
import { helpIconTarget, testHelpActions } from "../testUtils/helpTarget.js";

let helpActions;
const HelpShell = ({ children }) => <HelpActionsContext.Provider value={helpActions}>{children}</HelpActionsContext.Provider>;
import { withAppContext } from "../main.testSupport.jsx";

vi.mock("../appConfirm.jsx", () => ({ appConfirm: vi.fn(async () => true), useConfirm: () => vi.fn(), ConfirmHost: () => null }));

import { CharacterStudio } from "./CharacterStudio.jsx";

const IMAGE = { id: "image-alpha", type: "image", displayName: "Alpha", recipe: { normalizedSettings: { characterId: "char-1" } } };
const noop = () => {};
const context = (characters) => ({
  activeProject: { id: "project-1", name: "Noir" },
  addCharacterReference: noop,
  archiveCharacter: noop,
  assets: [IMAGE],
  attachCharacterLora: noop,
  characters,
  compareFaceLikeness: vi.fn(),
  createCharacter: noop,
  createCharacterLook: noop,
  createCharacterTestJob: noop,
  deleteAsset: noop,
  deleteCharacterLook: noop,
  detachCharacterLora: noop,
  imageModels: [],
  latestImageAssets: [],
  listArchivedCharacters: vi.fn(async () => []),
  loras: [],
  purgeAsset: noop,
  removeCharacterReference: noop,
  sendCharacterToImage: noop,
  sendCharacterToVideo: noop,
  setPreviewAsset: noop,
  updateAssetStatus: noop,
  updateCharacter: noop,
  updateCharacterLook: noop,
  updateCharacterLora: noop,
  updateCharacterReference: noop,
});
const MIRA = {
  id: "char-1",
  name: "Mira",
  type: "person",
  references: [{ assetId: "image-alpha", approved: true, asset: IMAGE }],
  approvedReferences: [{ assetId: "image-alpha", asset: IMAGE }],
  looks: [],
  loras: [],
};

const target = () => helpIconTarget(helpActions, "advanced", "Characters");
const press = async (element) => {
  await act(async () => element.click());
  await settle();
};
const buttonWithText = (root, text) => [...root.querySelectorAll("button")].find((button) => button.textContent.trim() === text);

describe("Characters help sub-views (SW-7501)", () => {
  let container;
  let root;
  beforeEach(() => {
    globalThis.IS_REACT_ACT_ENVIRONMENT = true;
    helpActions = testHelpActions();
    window.localStorage.clear();
    ({ container, root } = mountRoot());
  });
  afterEach(async () => {
    await unmountRoot(root, container);
  });

  async function render(characters) {
    await act(async () => root.render(<HelpShell>{withAppContext(context(characters), <CharacterStudio />)}</HelpShell>));
    await settle();
  }

  it("opens the section for the active tab, and the page topic with no character", async () => {
    await render([]);
    expect(target()).toEqual({ topic: "characters", anchor: null });
    await render([MIRA]);
    expect(target()).toEqual({ topic: "characters", anchor: "character" });
    for (const tab of ["assets", "angles", "poses", "test", "character"]) {
      await press(container.querySelector(`#character-tab-${tab}`));
      expect(target(), tab).toEqual({ topic: "characters", anchor: tab });
    }
  });

  it("opens the archived list's section while it is open", async () => {
    await render([MIRA]);
    await press(buttonWithText(container, "Show archived characters"));
    expect(target()).toEqual({ topic: "characters", anchor: "archived-characters" });
    await press(buttonWithText(container, "Hide archived characters"));
    expect(target()).toEqual({ topic: "characters", anchor: "character" });
  });

  it("opens the likeness section while a comparison is open on the visible Assets tab", async () => {
    await render([MIRA]);
    await press(container.querySelector("#character-tab-assets"));
    await press(container.querySelector("#character-panel-assets .likeness-compare-toggle"));
    expect(target()).toEqual({ topic: "characters", anchor: "compare-likeness" });
    // The Assets panel stays mounted when hidden; another tab's section wins.
    await press(container.querySelector("#character-tab-test"));
    expect(target()).toEqual({ topic: "characters", anchor: "test" });
  });
});
