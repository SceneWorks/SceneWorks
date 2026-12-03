// SW-6058 — the Video Studio RefMod picker's missing-file state: only an installed RefMod can be
// added; a selected RefMod whose file was removed, moved or changed is badged with the server's
// reason and offers Relink… or Remove; "Manage RefMods" opens the shared library.

import React, { act } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { click, mountRoot, setFileInput, unmountRoot } from "../testUtils/dom.js";

const apiCalls = vi.hoisted(() => []);
const catalog = vi.hoisted(() => ({ items: [] }));
vi.mock("../api.js", async (importOriginal) => {
  const actual = await importOriginal();
  return {
    ...actual,
    apiFetch: vi.fn(async (path, _token, options = {}) => {
      apiCalls.push({ path, options });
      if (path === "/api/v1/ref-mods") return catalog.items;
      if (path.endsWith("/relink")) return {};
      return {};
    }),
  };
});

import { AppContext } from "../context/AppContext.js";
import { useRefModCatalog } from "../hooks/useRefModCatalog.js";
import { RefModPicker } from "./RefModPicker.jsx";

// The studio owns one catalog and hands it to the picker (SW-6062).
function Studio(props) {
  const catalog = useRefModCatalog({ token: "t" });
  return <RefModPicker catalog={catalog} {...props} />;
}

const REF_MODS = [
  { id: "refmod_ok", name: "Ok", installState: "installed", tokenCount: 1024 },
  {
    id: "refmod_moved", name: "Moved", installState: "missing", tokenCount: 512,
    artifactState: { status: "missing", message: "RefMod “Moved” is missing its file — it was removed or moved." },
  },
  {
    id: "refmod_edited", name: "Edited", installState: "stale", tokenCount: 256,
    artifactState: { status: "stale", message: "RefMod “Edited” changed on disk since it was saved." },
  },
];

describe("Video Studio RefMod picker missing-file state (SW-6058)", () => {
  let container;
  let root;
  const onChange = vi.fn();

  beforeEach(() => {
    global.IS_REACT_ACT_ENVIRONMENT = true;
    apiCalls.length = 0;
    catalog.items = REF_MODS;
    ({ container, root } = mountRoot());
  });

  afterEach(async () => {
    await unmountRoot(root, container);
    vi.clearAllMocks();
  });

  async function render(selections, context = {}) {
    await act(async () => {
      root.render(
        <AppContext.Provider value={{ token: "t", jobs: [], ...context }}>
          <Studio cap={4} onChange={onChange} selections={selections} />
        </AppContext.Provider>,
      );
    });
    await act(async () => {});
  }

  it("badges project-library RefMods in the menu and the selection, as the library does (SW-6062)", async () => {
    catalog.items = [
      { id: "refmod_global", name: "Global", installState: "installed", scope: "global", tokenCount: 1024 },
      { id: "refmod_local", name: "Local", installState: "installed", scope: "project", projectId: "p1", tokenCount: 512 },
    ];
    await render([{ id: "refmod_local", strength: 1 }]);
    const options = [...container.querySelectorAll('select[aria-label="Add a RefMod"] option')].map((o) => o.textContent);
    expect(options).toEqual(["Add a saved RefMod…", "Global (1,024 tokens)"]);
    const selected = container.querySelector(".refmod-selection");
    expect(selected.querySelector(".refmod-badge").textContent).toBe("This project");
    await render([]);
    const listed = [...container.querySelectorAll('select[aria-label="Add a RefMod"] option')].map((o) => o.textContent);
    expect(listed).toContain("Local · This project (512 tokens)");
  });

  it("opens Training Studio's RefMod action from the empty-catalog link (SW-6062)", async () => {
    catalog.items = [];
    const openRefModCreation = vi.fn();
    const setActiveView = vi.fn();
    await render([], { openRefModCreation, setActiveView });
    await click([...container.querySelectorAll("button")].find((b) => b.textContent.includes("Create one")));
    expect(openRefModCreation).toHaveBeenCalledTimes(1);
    expect(setActiveView).not.toHaveBeenCalled();
  });

  it("offers only installed RefMods and badges selected ones whose file is missing or changed", async () => {
    await render([
      { id: "refmod_moved", strength: 1 },
      { id: "refmod_edited", strength: 0.5 },
    ]);
    const options = [...container.querySelectorAll('select[aria-label="Add a RefMod"] option')].map((o) => o.value);
    expect(options).toEqual(["", "refmod_ok"]);
    const [moved, edited] = [...container.querySelectorAll(".refmod-selection")];
    expect(moved.textContent).toContain("Missing file");
    expect(moved.textContent).toContain("removed or moved");
    expect(edited.textContent).toContain("Changed on disk");
    expect(edited.textContent).toContain("changed on disk since it was saved");
    const button = (item, text) => [...item.querySelectorAll("button")].find((b) => b.textContent === text);
    await click(button(moved, "Remove"));
    expect(onChange).toHaveBeenCalledWith([{ id: "refmod_edited", strength: 0.5 }]);

    await click(button(edited, "Relink…"));
    await act(async () =>
      setFileInput(container.querySelector('input[aria-label="Relink selected RefMod file"]'), [
        new File([new Uint8Array(4)], "edited.safetensors"),
      ]),
    );
    await act(async () => {});
    const relink = apiCalls.find((call) => call.path === "/api/v1/ref-mods/refmod_edited/relink");
    expect(relink.options.body.getAll("file").map((file) => file.name)).toEqual(["edited.safetensors"]);
    // The catalog is reloaded so the badge clears once the server reports the file installed.
    expect(apiCalls.filter((call) => call.path === "/api/v1/ref-mods").length).toBeGreaterThan(1);
  });

  it("opens the shared library to import, export, rename or delete, and adds a RefMod from it", async () => {
    await render([]);
    await click([...container.querySelectorAll("button")].find((b) => b.textContent === "Manage RefMods"));
    const library = container.querySelector('[aria-label="Saved RefMods"]');
    expect(library).toBeTruthy();
    expect(container.querySelector('input[aria-label="Import RefMod files"]')).toBeTruthy();
    const [ok, moved] = [...library.querySelectorAll(".refmod-catalog-item")];
    const add = (item) => [...item.querySelectorAll("button")].find((b) => b.textContent === "Add to render");
    expect(add(moved).disabled).toBe(true);
    await click(add(ok));
    expect(onChange).toHaveBeenCalledWith([{ id: "refmod_ok", strength: 1 }]);
  });
});
