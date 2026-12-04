import React, { act } from "react";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { mountRoot, unmountRoot } from "../testUtils/dom.js";

const api = vi.hoisted(() => ({ fetch: vi.fn(async () => [{ id: "refmod_ada", name: "Ada", artifactSha256: "a".repeat(64) }]) }));
vi.mock("../api.js", async (importOriginal) => ({ ...(await importOriginal()), apiFetch: api.fetch }));

import { AppContext } from "../context/AppContext.js";
import { AssetDetail } from "./assetPanels.jsx";

let container;
let root;
beforeEach(() => {
  global.IS_REACT_ACT_ENVIRONMENT = true;
  ({ container, root } = mountRoot());
});
afterEach(async () => {
  await unmountRoot(root, container);
  vi.clearAllMocks();
});

async function show(type, normalizedSettings) {
  const asset = { id: "a", type, projectId: "p", displayName: "Shot", file: { path: "a.png" }, recipe: { model: "m", normalizedSettings } };
  await act(async () => {
    root.render(
      <AppContext.Provider value={{ token: "t", models: [] }}>
        <AssetDetail asset={asset} characters={[]} availableTags={[]} onPreview={() => {}} />
      </AppContext.Provider>,
    );
  });
  await vi.waitFor(async () => {
    await act(async () => {});
    if (normalizedSettings.refModIds) expect(container.querySelector(".refmods-used")?.textContent).toContain("Ada");
  });
  return container.querySelector(".refmods-used")?.textContent;
}

it.each(["image", "video"])("names the RefMods an %s was rendered with, and their strengths", async (type) => {
  const refModIds = [{ id: "refmod_ada", strength: 0.5 }, { id: "refmod_deleted" }, { id: "refmod_zero", strength: 0 }];
  expect(await show(type, { refModIds })).toBe(
    "RefMods: Ada (strength 0.50), refmod_deleted (strength 1.00, no longer saved), refmod_zero (off, strength 0, no longer saved)",
  );
});

it("names a deleted RefMod by its recorded name and says when a file changed (SW-7369)", async () => {
  const refModIds = [
    { id: "refmod_ada", name: "Old name", artifactSha256: "b".repeat(64) },
    { id: "refmod_deleted", name: "Blue coat", artifactSha256: "c".repeat(64) },
  ];
  expect(await show("image", { refModIds })).toBe(
    "RefMods: Ada (strength 1.00, changed since), Blue coat (strength 1.00, no longer saved)",
  );
});

it("shows how the RefMods were composed, and a step curve over reference images alone", async () => {
  const refModComposition = {
    retention: "attribute_transfer", axes: [{ id: "look", value: -0.5 }], scrambleSeed: 7,
    stepCurve: { direction: "concept_at_end", shape: "linear", value: 1 },
  };
  const refModIds = [{
    id: "refmod_ada", strength: 1,
    options: { copies: 2, axis: { axis: "look", side: "a" }, frameCurve: { type: "perFrame", values: [1, 0] } },
  }];
  expect(await show("image", { refModIds, refModComposition })).toBe(
    "RefMods: Ada (strength 1.00, 2 copies, axis look side A, frame curve per frame)" +
      "RefMod composition: retention 0.40; axis look -0.50; scramble seed 7; step curve concept at end, linear, 1.00",
  );
  await show("image", { refModComposition: { stepCurve: refModComposition.stepCurve } });
  await vi.waitFor(async () => {
    await act(async () => {});
    expect(container.querySelector(".refmods-used")?.textContent).toBe("RefMod composition: step curve concept at end, linear, 1.00");
  });
});

it("shows and reads nothing for an asset rendered without RefMods", async () => {
  expect(await show("image", {})).toBeUndefined();
  expect(api.fetch.mock.calls.filter(([path]) => String(path).includes("ref-mods"))).toHaveLength(0);
});
