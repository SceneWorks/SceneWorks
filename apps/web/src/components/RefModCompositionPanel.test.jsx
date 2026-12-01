// SW-6062 — the Video Studio RefMod composition panel's editing state: RefMods stay on their axis
// by position while the axis is renamed (even through an empty name) and leave it when it is
// removed; the curve text boxes follow a curve restored from a preset or a replayed recipe.

import React, { act, useState } from "react";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { click, mountRoot, setInput, unmountRoot } from "../testUtils/dom.js";
import { AppContext } from "../context/AppContext.js";
import { RefModCompositionPanel } from "./RefModCompositionPanel.jsx";
import { editableRefModOptions, normalizeRefModOptions, refModAxisIndex } from "../refModComposition.js";
import { normalizeRefModSelections } from "../videoModelLimits.js";

const CATALOG = {
  refMods: [
    { id: "refmod_ada", name: "Ada", installState: "installed" },
    { id: "refmod_bo", name: "Bo", installState: "installed" },
  ],
  status: "ready",
};

// A studio that owns the editing state, as VideoStudio does; `latest` exposes it to the test.
const latest = { selections: null, composition: null, restore: null };
function Studio({ initialSelections, initialComposition = null }) {
  const [selections, setSelections] = useState(initialSelections);
  const [composition, setComposition] = useState(initialComposition);
  latest.selections = selections;
  latest.composition = composition;
  latest.restore = (next) => setSelections(next);
  return (
    <RefModCompositionPanel
      catalog={CATALOG}
      composition={composition}
      onApplyPromptHint={() => {}}
      onCompositionChange={setComposition}
      onSelectionsChange={setSelections}
      preview={{ status: "idle", preview: null, error: "" }}
      selections={selections}
    />
  );
}

describe("RefMod composition panel editing state (SW-6062)", () => {
  let container;
  let root;

  beforeEach(() => {
    global.IS_REACT_ACT_ENVIRONMENT = true;
    ({ container, root } = mountRoot());
  });

  afterEach(async () => {
    await unmountRoot(root, container);
  });

  async function render(props) {
    await act(async () => {
      root.render(
        <AppContext.Provider value={{ token: "t" }}>
          <Studio {...props} />
        </AppContext.Provider>,
      );
    });
  }
  const byLabel = (label) => container.querySelector(`[aria-label="${label}"]`);
  const button = (text) => [...container.querySelectorAll("button")].find((b) => b.textContent.trim() === text);
  async function choose(select, value) {
    await act(async () => {
      select.value = value;
      select.dispatchEvent(new Event("change", { bubbles: true }));
    });
  }
  const wire = () => normalizeRefModSelections(latest.selections);

  it("keeps RefMods on an axis through an empty name and sends only the canonical form", async () => {
    await render({
      initialSelections: [
        { id: "refmod_ada", strength: 1 },
        { id: "refmod_bo", strength: 1 },
      ],
    });
    await click(button("Add axis"));
    await choose(byLabel("Axis for Ada"), "0");
    await choose(byLabel("Axis side for Ada"), "b");
    expect(wire()[0].options).toEqual({ axis: { axis: "axis1", side: "b" } });

    // Clear the name: the RefMod stays on the axis (by position), and nothing unnamed is sent.
    await act(async () => setInput(byLabel("Axis 1 name"), ""));
    expect(byLabel("Axis for Ada").value).toBe("0");
    expect(byLabel("Axis for Ada").selectedOptions[0].textContent).toBe("Axis 1 (unnamed)");
    expect(wire()[0]).toEqual({ id: "refmod_ada", strength: 1 });
    // A new name carries it along.
    await act(async () => setInput(byLabel("Axis 1 name"), "mood"));
    expect(wire()[0].options).toEqual({ axis: { axis: "mood", side: "b" } });
    expect(wire()[1]).toEqual({ id: "refmod_bo", strength: 1 });
    // The editing state's index never reaches the wire.
    expect(JSON.stringify(wire())).not.toContain("index");
  });

  it("takes RefMods off a removed axis and keeps the rest on theirs", async () => {
    await render({
      initialSelections: [
        { id: "refmod_ada", strength: 1, options: { axis: { axis: "first", side: "a" } } },
        { id: "refmod_bo", strength: 1, options: { axis: { axis: "second", side: "b" } } },
      ],
      initialComposition: { axes: [{ id: "first", value: -0.5 }, { id: "second", value: 0.5 }] },
    });
    const remove = [...container.querySelectorAll(".refmod-axis")][0].querySelector("button");
    await click(remove);
    expect(latest.composition.axes).toEqual([{ id: "second", value: 0.5 }]);
    expect(wire()).toEqual([
      { id: "refmod_ada", strength: 1 },
      { id: "refmod_bo", strength: 1, options: { axis: { axis: "second", side: "b" } } },
    ]);
    expect(byLabel("Axis for Bo").value).toBe("0");
    // Renaming the remaining axis still carries Bo.
    await act(async () => setInput(byLabel("Axis 1 name"), "tone"));
    expect(wire()[1].options).toEqual({ axis: { axis: "tone", side: "b" } });
  });

  it("refreshes the curve text when a restored curve replaces the row's curve", async () => {
    await render({
      initialSelections: [
        { id: "refmod_ada", strength: 1, options: { frameCurve: { type: "controlPoints", points: [[0, 0], [1, 1]] } } },
      ],
    });
    expect(byLabel("Ada control points").value).toBe("0:0, 1:1");
    // A preset restore / recipe replay sets a different curve on the same row.
    await act(async () =>
      latest.restore([
        { id: "refmod_ada", strength: 1, options: { frameCurve: { type: "controlPoints", points: [[0, 1], [0.5, 0.2], [1, 0]] } } },
      ]),
    );
    expect(byLabel("Ada control points").value).toBe("0:1, 0.5:0.2, 1:0");
    await act(async () =>
      latest.restore([{ id: "refmod_ada", strength: 1, options: { frameCurve: { type: "perFrame", values: [1, 0.5, 0] } } }]),
    );
    expect(byLabel("Ada per-frame values").value).toBe("1, 0.5, 0");
    // Typing keeps the text as typed while it parses to the same curve.
    await act(async () => setInput(byLabel("Ada per-frame values"), "1,0.5,0"));
    expect(byLabel("Ada per-frame values").value).toBe("1,0.5,0");
  });

  it("keeps text the user is still typing when another control on the row changes (SW-6062)", async () => {
    await render({
      initialSelections: [{ id: "refmod_ada", strength: 1, options: { frameCurve: { type: "perFrame", values: [1, 0.5, 0] } } }],
    });
    // A half-typed value does not parse, so the curve is unchanged and an error is shown.
    await act(async () => setInput(byLabel("Ada per-frame values"), "1, 0.5, x"));
    expect(container.textContent).toContain("Write one number per latent frame");
    // Changing Copies rebuilds an equal curve object; the half-typed text survives.
    await act(async () => setInput(byLabel("Copies of Ada"), "2"));
    expect(wire()[0].options.copies).toBe(2);
    expect(byLabel("Ada per-frame values").value).toBe("1, 0.5, x");
    expect(container.textContent).toContain("Write one number per latent frame");
  });
});

describe("axis membership helpers (SW-6062)", () => {
  it("resolves membership by index first, then by name, and keeps the index out of the wire form", () => {
    const axes = [{ id: "a1" }, { id: "" }, { id: "a3" }];
    expect(refModAxisIndex({ axis: "", side: "a", index: 1 }, axes)).toBe(1);
    expect(refModAxisIndex({ axis: "a3", side: "a" }, axes)).toBe(2);
    expect(refModAxisIndex({ axis: "gone", side: "a" }, axes)).toBe(-1);
    expect(refModAxisIndex({ axis: "a1", side: "a", index: 9 }, axes)).toBe(0);
    expect(refModAxisIndex(undefined, axes)).toBe(-1);
    const editing = editableRefModOptions({ copies: 2, axis: { axis: "", side: "b", index: 1 } });
    expect(editing).toEqual({ copies: 2, axis: { axis: "", side: "b", index: 1 } });
    expect(normalizeRefModOptions(editing)).toEqual({ copies: 2 });
    expect(normalizeRefModOptions({ axis: { axis: "a3", side: "a", index: 2 } })).toEqual({ axis: { axis: "a3", side: "a" } });
    expect(editableRefModOptions({ copies: 1 })).toBeUndefined();
  });
});
