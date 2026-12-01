// SW-6058 — the shared RefMod library: import portable files (upload with legacy sidecars, or a
// host path), the metadata inspector, export (upstream file, without provenance, legacy sidecar),
// rename, delete, and the missing/stale state with relink.

import React, { act } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { click, mountRoot, setInput, setSelect, unmountRoot } from "../testUtils/dom.js";

const apiCalls = vi.hoisted(() => []);
const responses = vi.hoisted(() => ({ import: null, importError: null, relinkError: null }));
vi.mock("../api.js", async (importOriginal) => {
  const actual = await importOriginal();
  return {
    ...actual,
    apiFetch: vi.fn(async (path, _token, options = {}) => {
      apiCalls.push({ path, options });
      if (path === "/api/v1/ref-mods/import") {
        if (responses.importError) throw responses.importError;
        return responses.import;
      }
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
    responses.import = {
      imported: [{ id: "refmod_new", name: "adele (2)" }],
      rejected: [{ fileName: "bundle.safetensors", code: "reflora_bundle", error: "This file is not a usable RefMod — RefLoRA bundle" }],
    };
    responses.importError = null;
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
  const action = (item, text) => [...item.querySelectorAll("button")].find((b) => b.textContent === text);

  it("uploads RefMod files with their legacy sidecars and reports imported and refused files", async () => {
    await render();
    const input = container.querySelector('input[aria-label="Import RefMod files"]');
    await chooseFiles(input, [
      file("adele.safetensors"),
      file("legacy.safetensors"),
      file("legacy.json"),
      file("orphan.json"),
      file("huge_reflora.safetensors", 150 * 1024 * 1024),
    ]);
    const call = apiCalls.find((entry) => entry.path === "/api/v1/ref-mods/import");
    const form = call.options.body;
    expect(form).toBeInstanceOf(FormData);
    expect(form.getAll("file").map((f) => f.name)).toEqual(["adele.safetensors", "legacy.safetensors"]);
    expect(form.getAll("sidecar").map((f) => f.name)).toEqual(["legacy.json"]);
    expect(container.textContent).toContain("Imported 1 RefMod: “adele (2)”.");
    const problems = container.querySelector('[aria-label="RefMod problems"]').textContent;
    expect(problems).toContain("orphan.json: A legacy sidecar needs its <stem>.safetensors");
    expect(problems).toContain("huge_reflora.safetensors: Larger than the 32 MiB RefMod bound");
    expect(problems).toContain("bundle.safetensors: This file is not a usable RefMod — RefLoRA bundle");
    expect(reload).toHaveBeenCalled();
  });

  it("shows every refusal when nothing imports, and imports from a host path", async () => {
    responses.importError = new ApiError("nan.safetensors: not finite", {
      status: 400,
      context: { rejected: [{ fileName: "nan.safetensors", code: "non_finite", error: "a RefMod must be finite" }] },
    });
    await render();
    await chooseFiles(container.querySelector('input[aria-label="Import RefMod files"]'), [file("nan.safetensors")]);
    expect(container.textContent).toContain("nan.safetensors: a RefMod must be finite");

    responses.importError = null;
    await act(async () => setInput(container.querySelector('input[aria-label="Import RefMods from a path"]'), "/data/refmods/inbox"));
    await click([...container.querySelectorAll("button")].find((b) => b.textContent === "Import from path"));
    const call = apiCalls.filter((entry) => entry.path === "/api/v1/ref-mods/import").at(-1);
    expect(JSON.parse(call.options.body)).toEqual({ sources: [{ path: "/data/refmods/inbox" }] });
  });

  it("badges missing and stale RefMods, blocks their use and export, and relinks them", async () => {
    await render();
    const [adele, van, old] = items();
    expect(adele.textContent).toContain("identity · encode · video");
    expect(adele.textContent).toContain("Prompt hint: identity: RefMod dataset adele");
    expect(van.textContent).toContain("Missing file");
    expect(van.textContent).toContain("The saved file is missing.");
    expect(van.textContent).toContain("training (written as “pooled”)");
    expect(old.textContent).toContain("Changed on disk");
    expect(old.textContent).toContain("changed on disk since it was saved");
    for (const item of [van, old]) {
      expect(action(item, "Use in Video Studio").disabled).toBe(true);
      expect(action(item, "Export").disabled).toBe(true);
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
    await click(action(adele, "Details"));
    await act(async () => {});
    const inspector = container.querySelector('[aria-label="Metadata of minimaxh3_adele_v1_refmod"]');
    expect(inspector.textContent).toContain("1 × 24 × 8 × 64 × 64 F16");
    expect(inspector.textContent).toContain("training (written as “pooled”)");
    expect(inspector.textContent).toContain("identity — a specific person/character");
    expect(inspector.textContent).toContain("identity: RefMod dataset adele");
    expect(inspector.textContent).toContain("adele.safetensors (sha256 aaaaaaaaaaaa…");
    expect(inspector.textContent).toContain("custom");

    await click(action(adele, "Export"));
    await click(action(adele, "Export without provenance"));
    await click(action(adele, "Export .json sidecar"));
    const exports = apiCalls.filter((entry) => entry.path.includes("/export"));
    expect(exports.map((entry) => entry.path)).toEqual([
      "/api/v1/ref-mods/refmod_adele/export?provenance=keep&format=safetensors",
      "/api/v1/ref-mods/refmod_adele/export?provenance=strip&format=safetensors",
      "/api/v1/ref-mods/refmod_adele/export?provenance=keep&format=sidecar",
    ]);
    expect(exports.every((entry) => entry.options.responseType === "blob")).toBe(true);
    expect(saved.map((f) => f.name)).toEqual(["adele.safetensors", "adele.safetensors", "adele.json"]);
  });

  it("imports into this project's library and downloads explicit Hugging Face files or a URL", async () => {
    await render({ projectId: "project_1" });
    await act(async () => setSelect(container.querySelector('select[aria-label="Import into library"]'), "project"));
    await chooseFiles(container.querySelector('input[aria-label="Import RefMod files"]'), [file("adele.safetensors")]);
    const upload = apiCalls.find((entry) => entry.path === "/api/v1/ref-mods/import").options.body;
    expect(upload.get("scope")).toBe("project");
    expect(upload.get("projectId")).toBe("project_1");

    // Hugging Face: owner/repo plus explicit files; refused locally without files.
    responses.import = { imported: [], rejected: [], job: { id: "job_dl", type: "ref_mod_import" } };
    const field = (label) => container.querySelector(`[aria-label="${label}"]`);
    await act(async () => setInput(field("Hugging Face repo"), "someone/h3-refmods"));
    const download = () => [...container.querySelectorAll("button")].find((b) => b.textContent === "Download and import");
    await click(download());
    expect(container.textContent).toContain("whole-repo downloads are not supported");
    await act(async () => {
      const textarea = field("Repo RefMod files");
      Object.getOwnPropertyDescriptor(window.HTMLTextAreaElement.prototype, "value").set.call(
        textarea,
        "h3/adele.safetensors\nh3/vanellope.safetensors",
      );
      textarea.dispatchEvent(new Event("input", { bubbles: true }));
    });
    await click(download());
    const hf = apiCalls.filter((entry) => entry.path === "/api/v1/ref-mods/import").at(-1);
    expect(JSON.parse(hf.options.body)).toEqual({
      sources: [{ repo: "someone/h3-refmods", files: ["h3/adele.safetensors", "h3/vanellope.safetensors"] }],
      scope: "project",
      projectId: "project_1",
    });
    expect(container.textContent).toContain("Queued a download import (job_dl)");

    // URL.
    await click([...container.querySelectorAll("button")].find((b) => b.textContent === "URL"));
    await act(async () => setInput(field("RefMod URL"), "https://example.com/a_refmod.safetensors"));
    await click(download());
    const url = apiCalls.filter((entry) => entry.path === "/api/v1/ref-mods/import").at(-1);
    expect(JSON.parse(url.options.body).sources).toEqual([{ sourceUrl: "https://example.com/a_refmod.safetensors" }]);
  });

  it("addresses a project RefMod through its project", async () => {
    const projectRefMod = { ...SAVED[0], id: "refmod_p", scope: "project", projectId: "project_1" };
    await render({ projectId: "project_1", refMods: [projectRefMod] });
    expect(items()[0].textContent).toContain("This project");
    await click(action(items()[0], "Details"));
    await click(action(items()[0], "Export"));
    const paths = apiCalls.map((entry) => entry.path);
    expect(paths).toContain("/api/v1/ref-mods/refmod_p/inspect?projectId=project_1");
    expect(paths).toContain("/api/v1/ref-mods/refmod_p/export?projectId=project_1&provenance=keep&format=safetensors");
  });

  it("renames and deletes", async () => {
    const confirm = vi.spyOn(window, "confirm").mockReturnValue(true);
    await render();
    const [adele] = items();
    await click(action(adele, "Rename"));
    await act(async () => setInput(container.querySelector('input[aria-label="New name for adele"]'), "Adele Adkins"));
    await click([...container.querySelectorAll("button")].find((b) => b.textContent === "Save name"));
    const rename = apiCalls.find((entry) => entry.options.method === "PATCH");
    expect(rename.path).toBe("/api/v1/ref-mods/refmod_adele");
    expect(JSON.parse(rename.options.body)).toEqual({ name: "Adele Adkins" });
    await click(action(items()[0], "Delete"));
    expect(apiCalls.find((entry) => entry.options.method === "DELETE").path).toBe("/api/v1/ref-mods/refmod_adele");
    confirm.mockRestore();
  });
});
