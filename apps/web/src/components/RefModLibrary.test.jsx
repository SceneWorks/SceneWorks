// SW-6058 — the saved RefMod library on the Models page: the metadata inspector, export (upstream file, without provenance, legacy sidecar),
// rename, delete, and the missing/stale state with relink.

import React, { act } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { click, mountRoot, setInput, unmountRoot } from "../testUtils/dom.js";

const apiCalls = vi.hoisted(() => []);
const responses = vi.hoisted(() => ({ relinkError: null }));
vi.mock("../api.js", async (importOriginal) => {
  const actual = await importOriginal();
  return {
    ...actual,
    apiFetch: vi.fn(async (path, _token, options = {}) => {
      apiCalls.push({ path, options });
      if (path.endsWith("/inspect")) return INSPECTION;
      if (path.includes("/export")) return new Blob(["refmod-bytes"]);
      if (path.endsWith("/relink")) {
        if (responses.relinkError) throw responses.relinkError;
        return { ...SAVED[1], installState: "installed" };
      }
      return {};
    }),
  };
});
const saved = vi.hoisted(() => []);
vi.mock("../saveExportFile.js", () => ({
  saveExportFile: vi.fn(async (file) => {
    saved.push(file);
    return null;
  }),
}));

import { ApiError } from "../api.js";
import { chooseMenuItem, openMenu } from "../testUtils/refMods.js";
import { RefModLibrary } from "./RefModLibrary.jsx";

const SAVED = [
  {
    id: "refmod_adele", name: "adele", origin: "import", conceptType: "identity", mode: "encode", kind: "video",
    tokenCount: 8192, latent: { t: 8, h: 64, w: 64 }, installState: "installed", description: "RefMod dataset adele",
    promptHint: "identity: RefMod dataset adele", exportFileName: "adele.safetensors",
  },
  {
    id: "refmod_van", name: "vanellope", origin: "import", conceptType: "generic", mode: "training",
    modeAlias: "pooled", kind: "video", tokenCount: 2816, installState: "missing", exportFileName: "vanellope.safetensors",
    artifactState: { status: "missing", message: "RefMod “vanellope” is missing its file — it was removed or moved. Relink it." },
  },
  {
    id: "refmod_old", name: "old", conceptType: "style", mode: "encode", kind: "image", tokenCount: 256,
    installState: "stale", recipe: { name: "old" },
    artifactState: { status: "stale", message: "RefMod “old” changed on disk since it was saved." },
  },
];
const INSPECTION = {
  refMod: SAVED[0],
  metadata: {
    name: "minimaxh3_adele_v1_refmod", kind: "video", latentShape: [1, 24, 8, 64, 64], dtype: "F16",
    tokenCount: 8192, mode: "training", modeAlias: "pooled", conceptType: "identity",
    conceptDescription: "a specific person/character", description: "RefMod dataset adele", tags: ["26 img, 0 vid"],
    source: "stack", sourceShape: "1x64x64", pool: "full-res", optimizeSteps: 0, formatVersion: 2,
    promptHint: "identity: RefMod dataset adele", provenance: { imports: [] },
    recipe: { mode: "encode" }, imports: [{ sourceFileName: "adele.safetensors", sourceSha256: "a".repeat(64), importedAt: "2026-12-01" }],
    extraKeys: ["custom"],
  },
};

const file = (name, size = 16) => {
  const blob = new File([new Uint8Array(Math.min(size, 16))], name);
  Object.defineProperty(blob, "size", { value: size });
  return blob;
};

async function chooseFiles(input, files) {
  Object.defineProperty(input, "files", { value: files, configurable: true });
  await act(async () => {
    input.dispatchEvent(new Event("change", { bubbles: true }));
  });
  await act(async () => {});
}

describe("RefMod library (SW-6058)", () => {
  let container;
  let root;
  const reload = vi.fn();
  const onUse = vi.fn();

  beforeEach(() => {
    global.IS_REACT_ACT_ENVIRONMENT = true;
    apiCalls.length = 0;
    saved.length = 0;
    responses.relinkError = null;
    ({ container, root } = mountRoot());
  });

  afterEach(async () => {
    await unmountRoot(root, container);
    vi.clearAllMocks();
  });

  async function render(props = {}) {
    await act(async () => {
      root.render(
        <RefModLibrary
          onUse={onUse}
          refMods={SAVED}
          reload={reload}
          status="ready"
          token="test-token"
          {...props}
        />,
      );
    });
  }
  const items = () => [...container.querySelectorAll(".refmod-catalog-item")];
  const choose = (item, text) => chooseMenuItem(item, `More actions for ${item.querySelector("strong").textContent}`, text);
  const action = (item, text) => [...item.querySelectorAll("button")].find((b) => b.textContent === text);

  it("badges missing and stale RefMods, blocks their use and export, and relinks them", async () => {
    await render();
    const [adele, van, old] = items();
    expect(adele.textContent).toContain("Identity · encode · ");
    expect(van.textContent).toContain("Missing file");
    expect(van.textContent).toContain("is missing its file");
    expect(van.textContent).toContain("training (written as “pooled”)");
    expect(old.textContent).toContain("Changed on disk");
    expect(old.textContent).toContain("changed on disk since it was saved");
    for (const item of [van, old]) {
      expect(action(item, "Use in Video Studio")).toBeUndefined();
      const menu = await openMenu(item, `More actions for ${item.querySelector("strong").textContent}`);
      for (const text of ["Export", "Export without provenance", "Export .json sidecar"]) expect(menu.get(text).disabled).toBe(true);
      expect(action(item, "Relink…")).toBeTruthy();
    }
    expect(action(adele, "Relink…")).toBeUndefined();
    await click(action(adele, "Use in Video Studio"));
    expect(onUse).toHaveBeenCalledWith(SAVED[0]);

    await click(action(van, "Relink…"));
    await chooseFiles(container.querySelector('input[aria-label="Relink RefMod file"]'), [file("vanellope_example.safetensors")]);
    const relinkCall = apiCalls.find((entry) => entry.path === "/api/v1/ref-mods/refmod_van/relink");
    expect(relinkCall.options.body.getAll("file").map((f) => f.name)).toEqual(["vanellope_example.safetensors"]);
    expect(container.textContent).toContain("Relinked “vanellope”.");

    responses.relinkError = new ApiError("holds a different RefMod latent", { status: 400 });
    await click(action(old, "Relink…"));
    await chooseFiles(container.querySelector('input[aria-label="Relink RefMod file"]'), [file("other.safetensors")]);
    expect(container.textContent).toContain("holds a different RefMod latent");
  });

  it("inspects every metadata field and exports the file, without provenance, or as a sidecar", async () => {
    await render();
    const [adele] = items();
    await choose(adele, "Details");
    await act(async () => {});
    const inspector = container.querySelector('[aria-label="Metadata of minimaxh3_adele_v1_refmod"]');
    expect(inspector.textContent).toContain("1 × 24 × 8 × 64 × 64 F16");
    expect(inspector.textContent).toContain("training (written as “pooled”)");
    expect(inspector.textContent).toContain("identity — a specific person/character");
    expect(inspector.textContent).toContain("identity: RefMod dataset adele");
    expect(inspector.textContent).toContain("adele.safetensors (sha256 aaaaaaaaaaaa…");
    expect(inspector.textContent).toContain("custom");

    await choose(adele, "Export");
    await choose(adele, "Export without provenance");
    await choose(adele, "Export .json sidecar");
    const exports = apiCalls.filter((entry) => entry.path.includes("/export"));
    expect(exports.map((entry) => entry.path)).toEqual([
      "/api/v1/ref-mods/refmod_adele/export?provenance=keep&format=safetensors",
      "/api/v1/ref-mods/refmod_adele/export?provenance=strip&format=safetensors",
      "/api/v1/ref-mods/refmod_adele/export?provenance=keep&format=sidecar",
    ]);
    expect(exports.every((entry) => entry.options.responseType === "blob")).toBe(true);
    expect(saved.map((f) => f.name)).toEqual(["adele.safetensors", "adele.safetensors", "adele.json"]);
  });

  it("addresses a project RefMod through its project", async () => {
    const projectRefMod = { ...SAVED[0], id: "refmod_p", scope: "project", projectId: "project_1" };
    await render({ refMods: [projectRefMod] });
    expect(items()[0].textContent).toContain("This project");
    await choose(items()[0], "Details");
    await choose(items()[0], "Export");
    const paths = apiCalls.map((entry) => entry.path);
    expect(paths).toContain("/api/v1/ref-mods/refmod_p/inspect?projectId=project_1");
    expect(paths).toContain("/api/v1/ref-mods/refmod_p/export?projectId=project_1&provenance=keep&format=safetensors");
  });

  it("renames and deletes", async () => {
    const confirm = vi.spyOn(window, "confirm").mockReturnValue(true);
    await render();
    const [adele] = items();
    await choose(adele, "Rename");
    await act(async () => setInput(container.querySelector('input[aria-label="New name for adele"]'), "Adele Adkins"));
    await click([...container.querySelectorAll("button")].find((b) => b.textContent === "Save name"));
    const rename = apiCalls.find((entry) => entry.options.method === "PATCH");
    expect(rename.path).toBe("/api/v1/ref-mods/refmod_adele");
    expect(JSON.parse(rename.options.body)).toEqual({ name: "Adele Adkins" });
    await choose(items()[0], "Delete");
    expect(apiCalls.find((entry) => entry.options.method === "DELETE").path).toBe("/api/v1/ref-mods/refmod_adele");
    confirm.mockRestore();
  });

  it("says why the list is empty", async () => {
    await render({ refMods: [], emptyLabel: "No RefMods yet." });
    expect(container.textContent).toBe("No RefMods yet.");
  });
});
