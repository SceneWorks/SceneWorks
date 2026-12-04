// SW-6058 — importing portable RefMod files: upload with legacy sidecars, a host path, explicit Hugging
// Face files or a URL, into the global or the project's library; and the download licence gate (SW-6062).

import React, { act } from "react";
import { afterEach, beforeEach, describe, expect, it, onTestFinished, vi } from "vitest";
import { click, mountRoot, setInput, setSelect, unmountRoot } from "../testUtils/dom.js";

const apiCalls = vi.hoisted(() => []);
const responses = vi.hoisted(() => ({ import: null, importError: null }));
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
      return {};
    }),
  };
});

import { ApiError } from "../api.js";
import { AppContext } from "../context/AppContext.js";
import { RefModImport } from "./RefModImport.jsx";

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

// The import form opens on request, on one source at a time.
async function openImport(container, source) {
  const button = (text) => [...container.querySelectorAll("button")].find((b) => b.textContent === text);
  if (button("Import RefMods").getAttribute("aria-expanded") !== "true") await click(button("Import RefMods"));
  await click(button(source));
}

describe("RefMod import (SW-6058)", () => {
  let container;
  let root;
  const reload = vi.fn();

  beforeEach(() => {
    global.IS_REACT_ACT_ENVIRONMENT = true;
    apiCalls.length = 0;
    responses.import = {
      imported: [{ id: "refmod_new", name: "adele (2)" }],
      rejected: [{ fileName: "bundle.safetensors", code: "reflora_bundle", error: "This file is not a usable RefMod — RefLoRA bundle" }],
    };
    responses.importError = null;
    ({ container, root } = mountRoot());
  });

  afterEach(async () => {
    await unmountRoot(root, container);
    vi.clearAllMocks();
  });

  async function render(props = {}) {
    await act(async () => root.render(<RefModImport reload={reload} token="test-token" {...props} />));
  }

  it("uploads RefMod files with their legacy sidecars and reports imported and refused files", async () => {
    await render();
    expect(container.querySelector('[aria-label="Import RefMods"]'), "closed until wanted").toBeNull();
    await openImport(container, "Files");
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
    const problems = container.querySelector('[aria-label="RefMod import problems"]').textContent;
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
    await openImport(container, "Files");
    await chooseFiles(container.querySelector('input[aria-label="Import RefMod files"]'), [file("nan.safetensors")]);
    expect(container.textContent).toContain("nan.safetensors: a RefMod must be finite");

    responses.importError = null;
    await openImport(container, "Path");
    await act(async () => setInput(container.querySelector('input[aria-label="Import RefMods from a path"]'), "/data/refmods/inbox"));
    await click([...container.querySelectorAll("button")].find((b) => b.textContent === "Import from path"));
    const call = apiCalls.filter((entry) => entry.path === "/api/v1/ref-mods/import").at(-1);
    expect(JSON.parse(call.options.body)).toEqual({ sources: [{ path: "/data/refmods/inbox" }] });
  });

  it("imports into this project's library and downloads explicit Hugging Face files or a URL", async () => {
    await render({ projectId: "project_1" });
    await openImport(container, "Files");
    await act(async () => setSelect(container.querySelector('select[aria-label="Import into library"]'), "project"));
    await chooseFiles(container.querySelector('input[aria-label="Import RefMod files"]'), [file("adele.safetensors")]);
    const upload = apiCalls.find((entry) => entry.path === "/api/v1/ref-mods/import").options.body;
    expect(upload.get("scope")).toBe("project");
    expect(upload.get("projectId")).toBe("project_1");

    // Hugging Face: owner/repo plus explicit files; refused locally without files.
    responses.import = { imported: [], rejected: [], job: { id: "job_dl", type: "ref_mod_import" } };
    const field = (label) => container.querySelector(`[aria-label="${label}"]`);
    await openImport(container, "Hugging Face");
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
});

// SW-6062: a Hugging Face / URL download that supplies a licence-gated model's weights follows the
// Models screen's pre-download gate — the licence notice, an explicit acknowledgment checkbox, and
// `licenseAcknowledged: true` only once it is ticked; the API's licence refusal opens the same gate.
describe("RefMod download licence gate (SW-6062)", () => {
  let container;
  let root;
  const GATED = {
    id: "minimax_h3",
    name: "MiniMax-H3",
    requiresLicenseAcknowledgment: true,
    licenseUrl: "https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE",
    licenseNotice: "The MiniMax H3 Community License use restrictions apply to you.",
    downloads: [{ provider: "huggingface", repo: "MiniMaxAI/MiniMax-H3" }],
  };
  const OPEN = { id: "open_model", name: "Open", downloads: [{ provider: "huggingface", repo: "someone/open" }] };

  beforeEach(() => {
    global.IS_REACT_ACT_ENVIRONMENT = true;
    apiCalls.length = 0;
    responses.import = { imported: [], rejected: [], job: { id: "job_dl", type: "ref_mod_import" } };
    responses.importError = null;
    ({ container, root } = mountRoot());
  });
  afterEach(async () => {
    await unmountRoot(root, container);
    vi.clearAllMocks();
  });

  async function render(models = [GATED, OPEN]) {
    await act(async () => {
      root.render(
        <AppContext.Provider value={{ token: "test-token", models, setActiveView: vi.fn() }}>
          <RefModImport reload={vi.fn()} token="test-token" />
        </AppContext.Provider>,
      );
    });
    await act(async () => {});
    await openImport(container, "Hugging Face");
  }
  const field = (label) => container.querySelector(`[aria-label="${label}"]`);
  const download = () => [...container.querySelectorAll("button")].find((b) => b.textContent === "Download and import");
  const gate = () => field("RefMod download license");
  const imports = () => apiCalls.filter((entry) => entry.path === "/api/v1/ref-mods/import");
  async function typeFiles(text) {
    await act(async () => {
      const textarea = field("Repo RefMod files");
      Object.getOwnPropertyDescriptor(window.HTMLTextAreaElement.prototype, "value").set.call(textarea, text);
      textarea.dispatchEvent(new Event("input", { bubbles: true }));
    });
  }

  it("blocks a gated repo until the licence is ticked, then sends licenseAcknowledged", async () => {
    await render();
    await act(async () => setInput(field("Hugging Face repo"), "minimaxai/MiniMax-H3"));
    await typeFiles("refmods/ada_refmod.safetensors");
    await act(async () => {});
    expect(gate()).toBeTruthy();
    expect(gate().textContent).toContain("The MiniMax H3 Community License use restrictions apply to you.");
    expect(gate().textContent).toContain("MiniMax-H3");
    expect(download().disabled).toBe(true);
    await click(download());
    expect(imports()).toHaveLength(0);

    const checkbox = gate().querySelector('input[type="checkbox"]');
    await click(checkbox);
    expect(download().disabled).toBe(false);
    await click(download());
    expect(JSON.parse(imports().at(-1).options.body)).toEqual({
      sources: [{ repo: "minimaxai/MiniMax-H3", files: ["refmods/ada_refmod.safetensors"] }],
      licenseAcknowledged: true,
    });

    // A URL on the same repo is gated too, and needs its own tick.
    await click([...container.querySelectorAll("button")].find((b) => b.textContent === "URL"));
    await act(async () =>
      setInput(field("RefMod URL"), "https://huggingface.co/MiniMaxAI/MiniMax-H3/resolve/main/a_refmod.safetensors"),
    );
    expect(gate()).toBeTruthy();
    expect(download().disabled).toBe(true);
  });

  it("shows no licence checkbox for an ungated repo and sends no acknowledgment", async () => {
    await render();
    await act(async () => setInput(field("Hugging Face repo"), "someone/open"));
    await typeFiles("a_refmod.safetensors");
    expect(gate()).toBeNull();
    expect(container.querySelector('input[type="checkbox"]')).toBeNull();
    expect(download().disabled).toBe(false);
    await click(download());
    expect(JSON.parse(imports().at(-1).options.body)).not.toHaveProperty("licenseAcknowledged");
  });

  it("turns the API's licence refusal into the gate for that source", async () => {
    // The catalog this client holds does not list the gating repo (an OS-filtered download row).
    await render([{ ...GATED, downloads: [] }]);
    await act(async () => setInput(field("Hugging Face repo"), "MiniMaxAI/MiniMax-H3"));
    await typeFiles("a_refmod.safetensors");
    expect(gate()).toBeNull();
    responses.importError = new ApiError(
      "'MiniMaxAI/MiniMax-H3' supplies 'minimax_h3', which requires accepting its license before download.",
      { status: 403, code: "license_acknowledgment_required" },
    );
    await click(download());
    expect(container.textContent).toContain("MiniMax-H3 requires accepting its license before these files are downloaded");
    expect(gate().textContent).toContain("The MiniMax H3 Community License use restrictions apply to you.");
    expect(download().disabled).toBe(true);
    responses.importError = null;
    await click(gate().querySelector('input[type="checkbox"]'));
    await click(download());
    expect(JSON.parse(imports().at(-1).options.body).licenseAcknowledged).toBe(true);
  });

  it("needs no checkbox for a licence already accepted on the Models screen", async () => {
    const { apiFetch } = await import("../api.js");
    const original = apiFetch.getMockImplementation();
    onTestFinished(() => apiFetch.mockImplementation(original));
    apiFetch.mockImplementation(async (path, _token, options = {}) => {
      apiCalls.push({ path, options });
      if (path === "/api/v1/models/minimax_h3/license-acknowledgment") return { acknowledged: true };
      if (path === "/api/v1/ref-mods/import") return responses.import;
      return {};
    });
    await render();
    await act(async () => setInput(field("Hugging Face repo"), "MiniMaxAI/MiniMax-H3"));
    await typeFiles("a_refmod.safetensors");
    await act(async () => {});
    expect(gate()).toBeNull();
    await click(download());
    expect(JSON.parse(imports().at(-1).options.body)).not.toHaveProperty("licenseAcknowledged");
  });
});
