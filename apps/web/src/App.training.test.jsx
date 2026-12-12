import React, { act } from "react";
import { createRoot } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { App } from "./main.jsx";
import { API_BASE_URL } from "./api.js";
import { withTrainingStudioContext, withTrainingDataSetsLibraryContext, FakeEventSource, response, settle, field, buttonInside, openAdvancedSection, zImageTrainingTarget, zImageTrainingPresets, changeField } from "./main.testSupport.jsx";
import { chooseMenuItem, click, openMenu, setFileInput } from "./testUtils/dom.js";

// The Data Sets toolbar groups its actions into menus (SW-7467): Add images ▾ opens the add dialog
// on a source, Caption ▾ and Tools ▾ hold the rest, and the Dataset Doctor sits behind Review findings.
const openAddImages = (item = "From files (images + .txt/.json captions)…") => chooseMenuItem(document.body, "Add images", item);
const reviewDoctorFindings = async () => {
  const toggle = [...document.body.querySelectorAll("button")].find((button) => button.textContent === "Review findings");
  if (toggle.getAttribute("aria-expanded") !== "true") await click(toggle);
};

describe("SceneWorks app shell", () => {
  let container;
  let root;

  beforeEach(() => {
    global.IS_REACT_ACT_ENVIRONMENT = true;
    container = document.createElement("div");
    document.body.appendChild(container);
    FakeEventSource.instances = [];
    window.EventSource = FakeEventSource;
    window.localStorage.clear();
    global.fetch = vi.fn((url) => {
      const path = new URL(url).pathname;
      if (path.endsWith("/health")) {
        return Promise.resolve(response({ status: "ok", authRequired: false }));
      }
      if (path.endsWith("/access")) {
        return Promise.resolve(response({ authRequired: false }));
      }
      if (path.endsWith("/jobs/events/ticket")) {
        return Promise.resolve(response({ ticket: "stream-ticket" }));
      }
      if (path.endsWith("/projects")) {
        return Promise.resolve(response([{ id: "project-default", name: "Default Project" }]));
      }
      return Promise.resolve(response([]));
    });
  });

  afterEach(() => {
    act(() => {
      root?.unmount();
    });
    container.remove();
    vi.restoreAllMocks();
  });

  it("gates the studios behind workspace creation when no projects exist", async () => {
    const requests = [];
    global.fetch.mockImplementation((url, options = {}) => {
      const path = new URL(url).pathname;
      requests.push({ path, method: options.method ?? "GET" });
      if (path.endsWith("/health")) {
        return Promise.resolve(response({ status: "ok", authRequired: false }));
      }
      if (path.endsWith("/access")) {
        return Promise.resolve(response({ authRequired: false }));
      }
      if (path.endsWith("/jobs/events/ticket")) {
        return Promise.resolve(response({ ticket: "stream-ticket" }));
      }
      if (path.endsWith("/projects") && options.method === "POST") {
        return Promise.resolve(response({ id: "project-new", name: "My First Project" }));
      }
      return Promise.resolve(response([]));
    });

    root = createRoot(container);
    await act(async () => {
      root.render(<App />);
    });
    await settle();

    // With zero workspaces the studio area is replaced by the create gate.
    expect(container.textContent).toContain("Create your first workspace");

    await changeField(document.body.querySelector('[aria-label="Workspace name"]'), "My First Project");
    await act(async () => {
      buttonInside(container, "Create workspace").click();
    });
    await settle();

    // Creating the first workspace clears the gate and lands in a studio.
    expect(requests.some((request) => request.path.endsWith("/projects") && request.method === "POST")).toBe(true);
    expect(container.textContent).not.toContain("Create your first workspace");
  });

  it("opens the Train navigation item without exposing a queue action", async () => {
    global.fetch = vi.fn((url) => {
      const path = new URL(url).pathname;
      if (path.endsWith("/health")) {
        return Promise.resolve(response({ status: "ok", authRequired: false }));
      }
      if (path.endsWith("/access")) {
        return Promise.resolve(response({ authRequired: false }));
      }
      if (path.endsWith("/jobs/events/ticket")) {
        return Promise.resolve(response({ ticket: "stream-ticket" }));
      }
      if (path.endsWith("/projects")) {
        return Promise.resolve(response([{ id: "project-a", name: "Project A" }]));
      }
      if (path.includes("/training/datasets")) {
        return Promise.resolve(response([{ id: "dataset-a", name: "Portrait Set", modality: "image", itemCount: 2 }]));
      }
      return Promise.resolve(response([]));
    });

    root = createRoot(container);
    await act(async () => {
      root.render(<App />);
    });
    await settle();

    await act(async () => {
      [...document.body.querySelectorAll("button")].find((button) => button.textContent === "Train").click();
    });
    await settle();

    expect(container.textContent).toContain("Training Studio");
    expect(container.textContent).toContain("Configure the run");
    expect(container.textContent).toContain("Data Sets");
    expect(container.textContent).not.toContain("Rename & Caption");
    expect([...document.body.querySelectorAll("button")].some((button) => /queue training/i.test(button.textContent))).toBe(false);
  });

  it("keeps Training Studio focused on selecting existing datasets", async () => {
    root = createRoot(container);
    await act(async () => {
      root.render(
        withTrainingStudioContext({
          activeProject: { id: "project-a", name: "Project A" },
          datasets: [{ id: "dataset-a", name: "Portrait Set", modality: "image", itemCount: 2 }],
          onRefreshDatasets: () => {},
        }),
      );
    });

    // The Training Studio is a single work-panel — no tablist, and dataset building
    // lives in the separate Data Sets library (sc-10475).
    expect(container.querySelector(".training-config-panel")).toBeTruthy();
    expect(document.body.querySelector("[role='tablist']")).toBeNull();
    expect(container.textContent).not.toContain("Import images & captions");
  });

  // sc-10492: the actions row carries exactly two buttons. The preset-value strip, the
  // run-mode select and the dry-run explainer are gone. Validation chips survive, but
  // only for broken values (sc-10501) — asserted at the bottom of this test.
  it("closes the configure panel with only Reset defaults and Start training", async () => {
    root = createRoot(container);
    await act(async () => {
      root.render(
        withTrainingStudioContext({
          activeProject: { id: "project-a", name: "Project A" },
          datasets: [{ id: "dataset-a", name: "Portrait Set", modality: "image", itemCount: 2 }],
          trainingPresets: zImageTrainingPresets,
          trainingTargets: [zImageTrainingTarget],
        }),
      );
    });
    await settle();

    const actions = container.querySelector(".training-config-actions");
    expect([...actions.querySelectorAll("button")].map((button) => button.textContent)).toEqual([
      "Reset defaults",
      "Start training",
    ]);

    expect(container.querySelector(".training-preset-summary")).toBeNull();
    expect(container.querySelector(".training-run-mode")).toBeNull();
    expect(container.querySelector(".training-run-note")).toBeNull();
    expect(field(container, "Run mode")).toBeFalsy();
    expect(container.textContent).not.toContain("A dry run validates the training plan");

    // Nothing is filled in, so every issue is a `requirement` — those stay silent
    // (sc-10501). No dataset chip, no trigger-phrase chip.
    expect(container.querySelector(".validation-chips")).toBeNull();
    expect(container.textContent).not.toContain("Add a trigger phrase");
    // Readiness still has a home: the panel head's pill.
    expect(container.querySelector(".ready-pill").textContent).toBe("Needs input");
  });

  it("creates a training dataset from selected image assets", async () => {
    const createDataset = vi.fn(async (payload) => ({
      id: "dataset-new",
      name: payload.name,
      version: 1,
      items: payload.items.map((item) => ({ ...item, caption: { text: "", triggerWords: [] } })),
    }));

    root = createRoot(container);
    await act(async () => {
      root.render(
        withTrainingDataSetsLibraryContext({
          activeProject: { id: "project-a", name: "Project A" },
          assets: [{ id: "asset-a", type: "image", displayName: "Mira.png", file: { path: "assets/images/Mira.png", mimeType: "image/png" } }],
          createDataset,
          datasets: [],
        }),
      );
    });

    await changeField(field(container, "Dataset name"), "Mira Set");
    // Add the image via Add images ▾ → From the library…, which opens on the Asset Library tab.
    await openAddImages("From the library…");
    expect([...document.body.querySelectorAll('[role="tab"]')].find((tab) => tab.textContent === "Asset Library")
      .getAttribute("aria-selected")).toBe("true");
    await act(async () => {
      document.body.querySelector(".dataset-add-card").click();
    });
    await act(async () => {
      document.body.querySelector(".dataset-add-footer button.primary-action").click();
    });
    await act(async () => {
      [...document.body.querySelectorAll("button")].find((button) => button.textContent === "Create dataset").click();
    });

    expect(createDataset).toHaveBeenCalledWith(
      expect.objectContaining({
        name: "Mira Set",
        modality: "image",
        items: [expect.objectContaining({ assetId: "asset-a", displayName: "Mira.png" })],
      }),
    );
    expect(container.textContent).toContain("Dataset created");
  });

  it("creates an empty dataset automatically when starting a Parquet import", async () => {
    const createDataset = vi.fn(async (payload) => ({
      id: "dataset-parquet",
      name: payload.name,
      version: 1,
      items: payload.items,
    }));
    const createParquetImportJob = vi.fn(async () => ({ id: "job_parquet" }));

    root = createRoot(container);
    await act(async () => {
      root.render(
        withTrainingDataSetsLibraryContext({
          activeProject: { id: "project-a", name: "Project A" },
          assets: [],
          createDataset,
          createParquetImportJob,
          datasets: [],
        }),
      );
    });

    await changeField(field(container, "Dataset name"), "LAION Control Set");
    const importButton = (await openMenu(document.body, "Add images")).get("Import Parquet shards…");
    expect(importButton.disabled).toBe(false);
    await click(importButton);
    await changeField(field(document.body, "Parquet file or folder"), "D:\\laion2B-en-aesthetic-metadata");
    await act(async () => {
      [...document.body.querySelectorAll("button")].find((button) => button.textContent === "Start import").click();
    });

    expect(createDataset).toHaveBeenCalledWith(
      expect.objectContaining({
        name: "LAION Control Set",
        modality: "image",
        items: [],
      }),
    );
    expect(createParquetImportJob).toHaveBeenCalledWith(
      "dataset-parquet",
      expect.objectContaining({
        sourcePath: "D:\\laion2B-en-aesthetic-metadata",
        maxItems: 1000,
      }),
    );
    expect(container.textContent).toContain("Parquet import queued (job_parquet)");
  });

  it("reloads the open dataset when a Parquet import completes", async () => {
    let imported = false;
    const loadDataset = vi.fn(async () => ({
      id: "dataset-parquet",
      name: "LAION Control Set",
      version: imported ? 2 : 1,
      items: imported
        ? [{
            id: "pq_1",
            path: "images/pq_1.jpg",
            displayName: "pq_1.jpg",
            caption: { text: "a portrait", source: "imported", triggerWords: [] },
          }]
        : [],
    }));
    const refreshDatasets = vi.fn(async () => []);
    const context = (jobs) =>
      withTrainingDataSetsLibraryContext({
        activeProject: { id: "project-a", name: "Project A" },
        assets: [],
        datasets: [{ id: "dataset-parquet", name: "LAION Control Set", modality: "image", itemCount: imported ? 1 : 0 }],
        jobs,
        loadDataset,
        onRefreshDatasets: refreshDatasets,
      });

    root = createRoot(container);
    await act(async () => root.render(context([])));
    await act(async () => document.body.querySelector(".compact-selector-pill").click());
    await act(async () => {
      [...document.body.querySelectorAll(".compact-selector-item")]
        .find((button) => button.textContent.includes("LAION Control Set"))
        .click();
    });
    await settle();
    expect(document.body.querySelectorAll(".training-caption-card")).toHaveLength(0);

    imported = true;
    await act(async () => {
      root.render(
        context([{
          id: "job_parquet",
          type: "dataset_parquet_import",
          status: "completed",
          projectId: "project-a",
          payload: { datasetId: "dataset-parquet" },
          result: { datasetId: "dataset-parquet", importedItemCount: 1 },
        }]),
      );
    });
    await settle();

    expect(refreshDatasets).toHaveBeenCalledWith();
    expect(loadDataset).toHaveBeenCalledTimes(2);
    expect(document.body.querySelectorAll(".training-caption-card")).toHaveLength(1);
    expect(container.textContent).toContain("Parquet import completed with 1 image.");
  });

  it("imports caption sidecars alongside images and bakes them into the saved dataset", async () => {
    const createDataset = vi.fn(async (payload) => ({
      id: "dataset-new",
      name: payload.name,
      version: 1,
      items: payload.items,
    }));
    const uploadDatasetItem = vi.fn(async (file) => ({
      id: "dataset-upload-mira",
      datasetOnly: true,
      displayName: file.name,
      file: { path: "training/uploads/mira.png", mimeType: "image/png" },
    }));

    root = createRoot(container);
    await act(async () => {
      root.render(
        withTrainingDataSetsLibraryContext({
          activeProject: { id: "project-a", name: "Project A" },
          assets: [{ id: "asset-mira", type: "image", displayName: "mira.png", file: { path: "assets/images/mira.png", mimeType: "image/png" } }],
          createDataset,
          datasets: [],
          uploadDatasetItem,
        }),
      );
    });

    const imageFile = new File([new Uint8Array([1, 2, 3])], "mira.png", { type: "image/png" });
    const captionFile = new File(["a portrait of mira"], "mira.txt", { type: "text/plain" });
    // Import via the File tab of the add dialog (default tab).
    await openAddImages();
    const fileInput = document.body.querySelector(".dataset-add-dropzone input[type=file]");
    await act(async () => {
      Object.defineProperty(fileInput, "files", { configurable: true, value: [imageFile, captionFile] });
      fileInput.dispatchEvent(new window.Event("change", { bubbles: true }));
    });
    await settle();

    // Only the image is uploaded to dataset-owned staging; the .txt is parsed locally.
    expect(uploadDatasetItem).toHaveBeenCalledTimes(1);
    expect(container.textContent).toContain("Imported 1 image with 1 caption");

    await act(async () => {
      [...document.body.querySelectorAll("button")].find((button) => button.textContent === "Close").click();
    });
    await changeField(field(container, "Dataset name"), "Mira Set");
    await act(async () => {
      [...document.body.querySelectorAll("button")].find((button) => button.textContent === "Create dataset").click();
    });

    expect(createDataset).toHaveBeenCalledWith(
      expect.objectContaining({
        name: "Mira Set",
        items: [
          expect.objectContaining({
            path: "training/uploads/mira.png",
            caption: expect.objectContaining({ text: "a portrait of mira", source: "imported" }),
          }),
        ],
      }),
    );
  });

  it("keeps successful dataset uploads and reports failures for retry", async () => {
    const uploadDatasetItem = vi.fn(async (file) => {
      if (file.name === "bad.png") throw new Error("failed");
      return { id: file.name, displayName: file.name, file: { path: `training/uploads/${file.name}`, mimeType: "image/png" } };
    });
    root = createRoot(container);
    await act(async () => root.render(withTrainingDataSetsLibraryContext({
      activeProject: { id: "project-a", name: "Project A" }, assets: [], datasets: [], uploadDatasetItem,
    })));
    await openAddImages();
    const input = document.body.querySelector(".dataset-add-dropzone input[type=file]");
    await act(async () => {
      Object.defineProperty(input, "files", { configurable: true, value: [new File(["a"], "good.png", { type: "image/png" }), new File(["b"], "bad.png", { type: "image/png" })] });
      input.dispatchEvent(new Event("change", { bubbles: true }));
    });
    await settle();
    expect(container.textContent).toContain("Imported 1 image");
    expect(container.textContent).toContain("Failed to upload: bad.png");
  });

  it("shows upload progress and allows cancellation", async () => {
    let resolveUpload;
    let signal;
    const uploadDatasetItem = vi.fn((_file, _projectId, options) => {
      signal = options.signal;
      return new Promise((resolve) => { resolveUpload = resolve; });
    });
    root = createRoot(container);
    await act(async () => root.render(withTrainingDataSetsLibraryContext({
      activeProject: { id: "project-a", name: "Project A" }, assets: [], datasets: [], uploadDatasetItem,
    })));
    await openAddImages();
    const input = document.body.querySelector(".dataset-add-dropzone input[type=file]");
    await act(async () => {
      Object.defineProperty(input, "files", { configurable: true, value: [new File(["a"], "one.png", { type: "image/png" })] });
      input.dispatchEvent(new Event("change", { bubbles: true }));
    });
    expect(document.body.textContent).toContain("Uploading 0 of 1");
    await act(async () => [...document.body.querySelectorAll("button")].find((button) => button.textContent === "Cancel import").click());
    expect(signal.aborted).toBe(true);
    await act(async () => resolveUpload({ id: "late", displayName: "late.png", file: { path: "training/uploads/late.png" } }));
    expect(container.textContent).toContain("Import cancelled.");
    expect(container.textContent).not.toContain("Imported 1 image");
  });

  it("aborts an in-flight dataset import when the project switches and ignores its late result", async () => {
    let resolveUpload;
    let signal;
    const uploadDatasetItem = vi.fn((_file, _projectId, options) => {
      signal = options.signal;
      return new Promise((resolve) => { resolveUpload = resolve; });
    });
    const renderProject = (id) => withTrainingDataSetsLibraryContext({
      activeProject: { id, name: id }, assets: [], datasets: [], uploadDatasetItem,
    });
    root = createRoot(container);
    await act(async () => root.render(renderProject("project-a")));
    await openAddImages();
    const input = document.body.querySelector(".dataset-add-dropzone input[type=file]");
    await act(async () => {
      Object.defineProperty(input, "files", { configurable: true, value: [new File(["a"], "old.png", { type: "image/png" })] });
      input.dispatchEvent(new Event("change", { bubbles: true }));
    });
    expect(signal.aborted).toBe(false);
    await act(async () => root.render(renderProject("project-b")));
    expect(signal.aborted).toBe(true);
    await act(async () => resolveUpload({ id: "old", displayName: "old.png", file: { path: "training/uploads/old.png" } }));
    await settle();
    expect(container.textContent).not.toContain("Imported 1 image");
    expect(container.textContent).not.toContain("old.png");
  });

  it("does not mutate the API-returned asset record when flagging dataset-only (sc-8939)", async () => {
    // Capture the exact object the upload transport returns so we can assert the import
    // path treats it as immutable (the datasetOnly flag must land on a copy, not here).
    const returnedAsset = {
      id: "dataset-upload-mira",
      displayName: "mira.png",
      file: { path: "training/uploads/mira.png", mimeType: "image/png" },
    };
    const uploadDatasetItem = vi.fn(async () => returnedAsset);

    root = createRoot(container);
    await act(async () => {
      root.render(
        withTrainingDataSetsLibraryContext({
          activeProject: { id: "project-a", name: "Project A" },
          assets: [],
          datasets: [],
          createDataset: vi.fn(async (payload) => ({ id: "dataset-new", name: payload.name, version: 1, items: payload.items })),
          uploadDatasetItem,
        }),
      );
    });

    const imageFile = new File([new Uint8Array([1, 2, 3])], "mira.png", { type: "image/png" });
    await openAddImages();
    const fileInput = document.body.querySelector(".dataset-add-dropzone input[type=file]");
    await act(async () => {
      Object.defineProperty(fileInput, "files", { configurable: true, value: [imageFile] });
      fileInput.dispatchEvent(new window.Event("change", { bubbles: true }));
    });
    await settle();

    expect(uploadDatasetItem).toHaveBeenCalledTimes(1);
    // The returned record is unchanged — no datasetOnly leaked onto the shared instance.
    expect(returnedAsset).not.toHaveProperty("datasetOnly");
    expect(Object.keys(returnedAsset)).toEqual(["id", "displayName", "file"]);
  });

  it("opens and saves an existing training dataset membership", async () => {
    const loadDataset = vi.fn(async () => ({
      id: "dataset-a",
      name: "Portrait Set",
      version: 3,
      items: [{ assetId: "asset-a", displayName: "Mira.png", caption: { text: "mira portrait", triggerWords: [] } }],
    }));
    const updateDataset = vi.fn(async (datasetId, payload) => ({
      id: datasetId,
      name: payload.name,
      version: 4,
      items: payload.items.map((item) => ({ ...item, caption: item.caption ?? { text: "", triggerWords: [] } })),
    }));
    const assets = [
      { id: "asset-a", type: "image", displayName: "Mira.png", file: { path: "assets/images/Mira.png", mimeType: "image/png" } },
      { id: "asset-b", type: "image", displayName: "Mira close.png", file: { path: "assets/images/Mira-close.png", mimeType: "image/png" } },
    ];

    root = createRoot(container);
    await act(async () => {
      root.render(
        withTrainingDataSetsLibraryContext({
          activeProject: { id: "project-a", name: "Project A" },
          assets,
          datasets: [{ id: "dataset-a", name: "Portrait Set", modality: "image", itemCount: 1 }],
          loadDataset,
          updateDataset,
        }),
      );
    });

    await act(async () => {
      document.body.querySelector(".compact-selector-pill").click();
    });
    await act(async () => {
      [...document.body.querySelectorAll(".compact-selector-item")].find((button) => button.textContent.includes("Portrait Set")).click();
    });
    await settle();
    expect(loadDataset).toHaveBeenCalledWith("dataset-a");
    // The editor body shows only the dataset's own member (asset-a), not all assets.
    expect(document.body.querySelectorAll(".training-caption-card")).toHaveLength(1);
    expect(document.body.querySelector(".training-caption-grid").textContent).toContain("Mira.png");

    // Add the second asset through the Asset Library tab (current members excluded).
    await openAddImages();
    await act(async () => {
      [...document.body.querySelectorAll('[role="tab"]')].find((tab) => tab.textContent === "Asset Library").click();
    });
    await act(async () => {
      document.body.querySelector(".dataset-add-card").click();
    });
    await act(async () => {
      document.body.querySelector(".dataset-add-footer button.primary-action").click();
    });
    await act(async () => {
      [...document.body.querySelectorAll("button")].find((button) => button.textContent === "Save dataset").click();
    });

    expect(updateDataset).toHaveBeenCalledWith(
      "dataset-a",
      expect.objectContaining({
        name: "Portrait Set",
        items: [
          expect.objectContaining({ assetId: "asset-a" }),
          expect.objectContaining({ assetId: "asset-b" }),
        ],
      }),
    );
    expect(container.textContent).toContain("Dataset changes saved");
  });

  it("scopes the add dialog: Library excludes Character Studio outputs, Character tab pulls them in (sc-2026)", async () => {
    const createDataset = vi.fn(async (payload) => ({ id: "dataset-new", name: payload.name, version: 1, items: payload.items }));
    const assets = [
      {
        id: "asset-lib",
        type: "image",
        displayName: "Studio render.png",
        origin: "image_studio",
        file: { path: "assets/images/studio.png", mimeType: "image/png" },
      },
      {
        id: "asset-char",
        type: "image",
        displayName: "Kelsie hero.png",
        origin: "character_studio",
        recipe: { normalizedSettings: { characterId: "char-1" } },
        file: { path: "assets/images/kelsie.png", mimeType: "image/png" },
      },
    ];

    root = createRoot(container);
    await act(async () => {
      root.render(
        withTrainingDataSetsLibraryContext({
          activeProject: { id: "project-a", name: "Project A" },
          assets,
          characters: [{ id: "char-1", name: "Kelsie" }],
          createDataset,
          datasets: [],
        }),
      );
    });

    await changeField(field(container, "Dataset name"), "Kelsie Set");
    await openAddImages();

    // Asset Library tab is scoped: the Character Studio output is hidden.
    await act(async () => {
      [...document.body.querySelectorAll('[role="tab"]')].find((tab) => tab.textContent === "Asset Library").click();
    });
    const libraryCards = [...document.body.querySelectorAll(".dataset-add-card")];
    expect(libraryCards).toHaveLength(1);
    expect(libraryCards[0].textContent).toContain("Studio render.png");

    // Character tab intentionally surfaces the character's image (its character_studio output).
    await act(async () => {
      [...document.body.querySelectorAll('[role="tab"]')].find((tab) => tab.textContent === "Character").click();
    });
    const characterCards = [...document.body.querySelectorAll(".dataset-add-card")];
    expect(characterCards).toHaveLength(1);
    expect(characterCards[0].textContent).toContain("Kelsie hero.png");
    await act(async () => {
      characterCards[0].click();
    });
    await act(async () => {
      document.body.querySelector(".dataset-add-footer button.primary-action").click();
    });

    // The editor body is the member grid only — no all-asset picker remains.
    expect(document.body.querySelector(".training-asset-picker")).toBeNull();
    expect(document.body.querySelector(".training-caption-grid").textContent).toContain("Kelsie hero.png");

    await act(async () => {
      [...document.body.querySelectorAll("button")].find((button) => button.textContent === "Create dataset").click();
    });
    // Importing from the Character tab associates the dataset with that
    // character (sc-2022).
    expect(createDataset).toHaveBeenCalledWith(
      expect.objectContaining({
        characterId: "char-1",
        items: [expect.objectContaining({ assetId: "asset-char" })],
      }),
    );
  });

  it("shows a cover thumbnail per dataset and a New dataset item in the selector (sc-2025)", async () => {
    root = createRoot(container);
    await act(async () => {
      root.render(
        withTrainingDataSetsLibraryContext({
          activeProject: { id: "project-a", name: "Project A" },
          assets: [],
          datasets: [
            { id: "dataset-a", name: "Portrait Set", modality: "image", itemCount: 3, coverPath: "training/datasets/dataset-a/images/item_0001.png" },
          ],
        }),
      );
    });

    // Pill shows the New-dataset draft placeholder before anything is opened.
    expect(document.body.querySelector(".compact-selector-pill").textContent).toContain("New dataset");

    await act(async () => {
      document.body.querySelector(".compact-selector-pill").click();
    });

    // A "New dataset" create item sits at the top of the dropdown.
    expect(document.body.querySelector(".compact-selector-create").textContent).toContain("New dataset");

    // Every dataset row renders its server-provided cover thumbnail.
    const datasetItem = [...document.body.querySelectorAll(".compact-selector-item")].find((button) =>
      button.textContent.includes("Portrait Set"),
    );
    const cover = datasetItem.querySelector("img");
    expect(cover).not.toBeNull();
    expect(cover.getAttribute("src")).toContain("training/datasets/dataset-a/images/item_0001.png");
  });

  it("lets users remove unavailable dataset assets before saving", async () => {
    const loadDataset = vi.fn(async () => ({
      id: "dataset-a",
      name: "Portrait Set",
      version: 3,
      items: [
        { assetId: "asset-a", displayName: "Mira.png", caption: { text: "mira portrait", triggerWords: [] } },
        { assetId: "asset-missing", displayName: "Missing.png", caption: { text: "missing portrait", triggerWords: [] } },
      ],
    }));
    const updateDataset = vi.fn(async (datasetId, payload) => ({
      id: datasetId,
      name: payload.name,
      version: 4,
      items: payload.items,
    }));

    root = createRoot(container);
    await act(async () => {
      root.render(
        withTrainingDataSetsLibraryContext({
          activeProject: { id: "project-a", name: "Project A" },
          assets: [{ id: "asset-a", type: "image", displayName: "Mira.png", file: { path: "assets/images/Mira.png", mimeType: "image/png" } }],
          datasets: [{ id: "dataset-a", name: "Portrait Set", modality: "image", itemCount: 2 }],
          loadDataset,
          updateDataset,
        }),
      );
    });

    await act(async () => {
      document.body.querySelector(".compact-selector-pill").click();
    });
    await act(async () => {
      [...document.body.querySelectorAll(".compact-selector-item")].find((button) => button.textContent.includes("Portrait Set")).click();
    });
    await settle();

    expect(container.textContent).toContain("Asset is no longer available");
    expect([...document.body.querySelectorAll("button")].find((button) => button.textContent === "Save dataset").disabled).toBe(true);

    await act(async () => {
      [...document.body.querySelectorAll("button")].find((button) => button.textContent === "Remove").click();
    });
    await act(async () => {
      [...document.body.querySelectorAll("button")].find((button) => button.textContent === "Save dataset").click();
    });

    expect(updateDataset).toHaveBeenCalledWith(
      "dataset-a",
      expect.objectContaining({
        items: [expect.objectContaining({ assetId: "asset-a" })],
      }),
    );
  });

  it("does not save unchanged existing datasets", async () => {
    const loadDataset = vi.fn(async () => ({
      id: "dataset-a",
      name: "Portrait Set",
      version: 3,
      items: [{ assetId: "asset-a", displayName: "Mira.png", caption: { text: "mira portrait", triggerWords: [] } }],
    }));
    const updateDataset = vi.fn();

    root = createRoot(container);
    await act(async () => {
      root.render(
        withTrainingDataSetsLibraryContext({
          activeProject: { id: "project-a", name: "Project A" },
          assets: [{ id: "asset-a", type: "image", displayName: "Mira.png", file: { path: "assets/images/Mira.png", mimeType: "image/png" } }],
          datasets: [{ id: "dataset-a", name: "Portrait Set", modality: "image", itemCount: 1 }],
          loadDataset,
          updateDataset,
        }),
      );
    });

    await act(async () => {
      document.body.querySelector(".compact-selector-pill").click();
    });
    await act(async () => {
      [...document.body.querySelectorAll(".compact-selector-item")].find((button) => button.textContent.includes("Portrait Set")).click();
    });
    await settle();

    const saveButton = [...document.body.querySelectorAll("button")].find((button) => button.textContent === "Save dataset");
    expect(saveButton.disabled).toBe(true);
    expect(updateDataset).not.toHaveBeenCalled();
  });

  // Open the lone "Portrait Set" dataset through the compact selector.
  async function openPortraitSet() {
    await act(async () => {
      document.body.querySelector(".compact-selector-pill").click();
    });
    await act(async () => {
      [...document.body.querySelectorAll(".compact-selector-item")].find((button) => button.textContent.includes("Portrait Set")).click();
    });
    await settle();
  }

  function singleItemDataset() {
    return {
      id: "dataset-a",
      name: "Portrait Set",
      version: 3,
      items: [
        {
          id: "item_0001",
          assetId: "asset-a",
          path: "images/item_0001.png",
          displayName: "item_0001.png",
          caption: { text: "mira portrait", source: "manual", triggerWords: [] },
        },
      ],
    };
  }

  it("edits a caption inline and saves it with the dataset (sc-2025)", async () => {
    const updateDataset = vi.fn(async (datasetId, payload) => ({ id: datasetId, name: payload.name, version: 4, items: payload.items }));
    root = createRoot(container);
    await act(async () => {
      root.render(
        withTrainingDataSetsLibraryContext({
          activeProject: { id: "project-a", name: "Project A" },
          assets: [{ id: "asset-a", type: "image", displayName: "Mira.png", file: { path: "assets/images/Mira.png", mimeType: "image/png" } }],
          datasets: [{ id: "dataset-a", name: "Portrait Set", modality: "image", itemCount: 1 }],
          loadDataset: vi.fn(async () => singleItemDataset()),
          updateDataset,
        }),
      );
    });
    await openPortraitSet();

    const caption = document.body.querySelector(".training-caption-card-text");
    expect(caption.value).toBe("mira portrait");
    await changeField(caption, "mira studio portrait");
    await act(async () => {
      [...document.body.querySelectorAll("button")].find((button) => button.textContent === "Save dataset").click();
    });

    expect(updateDataset).toHaveBeenCalledWith(
      "dataset-a",
      expect.objectContaining({
        items: [expect.objectContaining({ assetId: "asset-a", caption: expect.objectContaining({ text: "mira studio portrait", source: "manual" }) })],
      }),
    );
  });

  it("persists an unsaved caption edit when a Doctor fix-action runs (sc-11164)", async () => {
    // Regression guard for F-005: the memoized `datasetDoctor` bundle used to freeze its six
    // fix-action handlers at the render where readiness last resolved, so a caption edit made
    // afterward was invisible to the captured `persistDataset()` closure — clicking any Doctor
    // action then saved (and reverted to) the stale pre-edit snapshot.
    const updateDataset = vi.fn(async (datasetId, payload) => ({ id: datasetId, name: payload.name, version: 4, items: payload.items }));
    const createAnalysisJob = vi.fn(async () => ({ id: "job-analyze-1" }));
    // Readiness resolves ONCE at open; the Doctor bundle's deps [readiness, readinessLoading]
    // never change again, so a frozen handler captures the pre-edit state — the exact bug.
    const loadReadiness = vi.fn(async () => ({
      gate: "needs_attention",
      subScores: { technical: 0.8 },
      counts: { info: 0, warn: 1, fatal: 0 },
      itemCount: 1,
      items: [],
      datasetFlags: [],
    }));
    root = createRoot(container);
    await act(async () => {
      root.render(
        withTrainingDataSetsLibraryContext({
          activeProject: { id: "project-a", name: "Project A" },
          assets: [{ id: "asset-a", type: "image", displayName: "Mira.png", file: { path: "assets/images/Mira.png", mimeType: "image/png" } }],
          datasets: [{ id: "dataset-a", name: "Portrait Set", modality: "image", itemCount: 1 }],
          loadDataset: vi.fn(async () => singleItemDataset()),
          loadReadiness,
          createAnalysisJob,
          updateDataset,
        }),
      );
    });
    await openPortraitSet();
    await settle();

    // The Doctor readout (and its always-available "Analyze photos" action) is behind Review findings.
    expect(loadReadiness).toHaveBeenCalled();
    await reviewDoctorFindings();
    const analyzeButton = [...document.body.querySelectorAll("button")].find((button) => button.textContent.includes("Analyze photos"));
    expect(analyzeButton).toBeTruthy();

    // Edit a caption AFTER readiness resolved (memo deps stay unchanged from here on).
    const caption = document.body.querySelector(".training-caption-card-text");
    expect(caption.value).toBe("mira portrait");
    await changeField(caption, "mira studio portrait");

    // Fire the Doctor fix-action; it routes through persistDataset().
    await act(async () => {
      analyzeButton.click();
    });
    await settle();

    // The persisted payload must carry the NEW caption — proving the handler read current
    // state, not the frozen pre-edit snapshot (which would silently revert the edit).
    expect(updateDataset).toHaveBeenCalledWith(
      "dataset-a",
      expect.objectContaining({
        items: [expect.objectContaining({ assetId: "asset-a", caption: expect.objectContaining({ text: "mira studio portrait" }) })],
      }),
    );
  });

  it.each([false, true])("renders dataset-owned similar images and persists manual deletion with the latest caption edits (retry: %s)", async (failSecondSave) => {
    let dataset = {
      id: "dataset-a", name: "Portrait Set", version: 3,
      items: [
        { id: "keep", path: "images/keep.png", displayName: "keep.png", caption: { text: "keep", source: "manual" } },
        { id: "delete", path: "images/delete.png", displayName: "delete.png", caption: { text: "delete", source: "manual" } },
      ],
    };
    const updateDataset = vi.fn(async (id, payload) => {
      if (failSecondSave && updateDataset.mock.calls.length === 2) throw new Error("Dataset save failed");
      dataset = {
        ...dataset, ...payload, version: dataset.version + 1,
        items: payload.items.map((item) => ({ ...item, path: `images/${item.id}.png` })),
      };
      return dataset;
    });
    const loadReadiness = vi.fn(async () => ({
      gate: "needs_attention", counts: { warn: dataset.items.length, fatal: 0 }, itemCount: dataset.items.length,
      items: dataset.items.map((item) => ({
        itemId: item.id,
        flags: dataset.items.length > 1
          ? [{ check: "near_duplicate_embedding", severity: "warn", value: 0.98, peers: dataset.items.filter((peer) => peer.id !== item.id).map((peer) => peer.id) }]
          : [],
      })),
    }));
    root = createRoot(container);
    await act(async () => root.render(withTrainingDataSetsLibraryContext({
      activeProject: { id: "project-a", name: "Project A" },
      assets: [],
      datasets: [{ id: dataset.id, name: dataset.name, modality: "image", itemCount: 2 }],
      loadDataset: vi.fn(async () => dataset), updateDataset, loadReadiness,
    })));
    await openPortraitSet();
    await reviewDoctorFindings();
    const row = container.querySelector(".dataset-doctor-nearup");
    expect(row.querySelectorAll("img")).toHaveLength(2);
    expect([...row.querySelectorAll("img")].every((img) => img.src.includes("/training/datasets/dataset-a/images/"))).toBe(true);
    await changeField(container.querySelector(".training-caption-card-text"), "updated caption");
    await act(async () => row.querySelector('input[aria-label="Select delete.png"]').click());
    await act(async () => row.querySelector("button").click());
    await settle();
    if (failSecondSave) {
      expect(container.textContent).toContain("Dataset save failed");
      expect(container.querySelectorAll(".training-caption-card-text")).toHaveLength(2);
      expect(row.querySelector('input[aria-label="Select delete.png"]').checked).toBe(true);
      expect(row.querySelector("button").disabled).toBe(false);
      await act(async () => row.querySelector("button").click());
      await settle();
    }
    expect(updateDataset).toHaveBeenLastCalledWith("dataset-a", expect.objectContaining({
      items: [expect.objectContaining({ id: "keep", caption: expect.objectContaining({ text: "updated caption" }) })],
    }));
    expect(container.textContent).toContain("Deleted 1 image from the dataset");
    expect(container.textContent).not.toContain("keeping the sharpest");
    expect(container.querySelector(".dataset-doctor"), "findings stay expanded").not.toBeNull();
    expect(container.querySelector(".dataset-doctor-nearup")).toBeNull();
    expect(container.querySelectorAll(".training-caption-card-text")).toHaveLength(1);
  });

  it.each([false, true])("cancels a closed picker upload and ignores its late failure=%s", async (failUpload) => {
    let resolveUpload;
    let rejectUpload;
    let signal;
    const uploadDatasetItem = vi.fn((_file, _projectId, options) => {
      signal = options.signal;
      return new Promise((resolve, reject) => { resolveUpload = resolve; rejectUpload = reject; });
    });
    const editTarget = { ...zImageTrainingTarget, id: "qwen_image_edit_lora", baseModel: "qwen_image_2_1", limits: { ...zImageTrainingTarget.limits, maxReferenceImages: 3 } };
    const dataset = singleItemDataset();
    dataset.items.push({ id: "item_0002", assetId: "asset-b", displayName: "second.png", caption: { text: "second", source: "manual", triggerWords: [] } });
    const assets = [
      { id: "asset-a", type: "image", displayName: "item_0001.png", file: { path: "assets/a.png", mimeType: "image/png" } },
      { id: "asset-b", type: "image", displayName: "second.png", file: { path: "assets/b.png", mimeType: "image/png" } },
      { id: "asset-c", type: "image", displayName: "candidate.png", file: { path: "assets/c.png", mimeType: "image/png" } },
    ];
    root = createRoot(container);
    await act(async () => root.render(withTrainingDataSetsLibraryContext({
      activeProject: { id: "project-a", name: "Project A" }, assets,
      datasets: [{ id: "dataset-a", name: "Portrait Set", modality: "image", itemCount: 2 }],
      loadDataset: vi.fn(async () => dataset), trainingTargets: [editTarget], uploadDatasetItem,
    })));
    await openPortraitSet();
    await chooseMenuItem(document.body, "Tools", "Edit pairs");
    await act(async () => container.querySelector('[aria-label="Add references to item_0001.png"]').click());
    let dialog = document.body.querySelector(".dataset-add-modal");
    const input = dialog.querySelector('input[type="file"]');
    await act(async () => {
      Object.defineProperty(input, "files", { configurable: true, value: [new File(["a"], "old.png", { type: "image/png" })] });
      input.dispatchEvent(new Event("change", { bubbles: true }));
    });
    expect(signal.aborted).toBe(false);
    await act(async () => [...dialog.querySelectorAll("button")].find((button) => button.textContent === "Close").click());
    expect(signal.aborted).toBe(true);
    await act(async () => container.querySelector('[aria-label="Add references to second.png"]').click());
    dialog = document.body.querySelector(".dataset-add-modal");
    await act(async () => [...dialog.querySelectorAll('[role="tab"]')].find((tab) => tab.textContent === "Asset Library").click());
    const candidate = [...dialog.querySelectorAll('[role="option"]')].find((option) => option.textContent.includes("candidate.png"));
    await act(async () => candidate.click());
    await act(async () => {
      if (failUpload) rejectUpload(new Error("old upload failed"));
      else resolveUpload({ id: "late", type: "image", displayName: "old.png", file: { path: "training/uploads/old.png", mimeType: "image/png" } });
    });
    await settle();
    expect(document.body.querySelector(".dataset-add-modal")).toBe(dialog);
    expect(dialog.textContent).toContain("Add reference images to second.png");
    expect(candidate.getAttribute("aria-selected")).toBe("true");
    expect(dialog.textContent).not.toContain("old.png");
    expect(dialog.textContent).not.toContain("old upload failed");
    expect(container.textContent).not.toContain("Attached 1 of 1 references");
  });

  it("reports rejected reference uploads at the cap and retains the rejected selection", async () => {
    const uploadDatasetItem = vi.fn(async (file) => ({
      id: `upload-${file.name}`, type: "image", displayName: file.name,
      file: { path: `training/uploads/${file.name}`, mimeType: "image/png" },
    }));
    const editTarget = {
      ...zImageTrainingTarget,
      id: "qwen_image_edit_lora",
      baseModel: "qwen_image_2_1",
      limits: { ...zImageTrainingTarget.limits, maxReferenceImages: 1 },
    };
    root = createRoot(container);
    await act(async () => root.render(withTrainingDataSetsLibraryContext({
      activeProject: { id: "project-a", name: "Project A" },
      assets: [{ id: "asset-a", type: "image", displayName: "item_0001.png", file: { path: "assets/images/a.png", mimeType: "image/png" } }],
      datasets: [{ id: "dataset-a", name: "Portrait Set", modality: "image", itemCount: 1 }],
      loadDataset: vi.fn(async () => singleItemDataset()),
      trainingTargets: [editTarget], uploadDatasetItem,
    })));
    await openPortraitSet();
    await chooseMenuItem(document.body, "Tools", "Edit pairs");
    await act(async () => document.body.querySelector('[aria-label="Add references to item_0001.png"]').click());
    const input = document.body.querySelector('.dataset-add-dropzone input[type="file"]');
    await act(async () => {
      Object.defineProperty(input, "files", { configurable: true, value: [
        new File(["a"], "accepted.png", { type: "image/png" }),
        new File(["b"], "rejected.png", { type: "image/png" }),
      ] });
      input.dispatchEvent(new Event("change", { bubbles: true }));
    });
    await settle();
    const dialog = document.body.querySelector('.dataset-add-modal');
    expect(dialog).not.toBeNull();
    expect(dialog.textContent).toContain("Attached 1 of 2 references. Maximum 1 reference; 1 not added.");
    const selected = dialog.querySelector('[role="option"][aria-selected="true"]');
    expect(selected?.textContent).toContain("rejected.png");
    expect(container.textContent).toContain("1 / 1");
    expect(container.textContent).not.toContain("Imported 2 of 2 references");
    await act(async () => [...dialog.querySelectorAll("button")].find((button) => button.textContent.trim() === "Add 1").click());
    expect(dialog.textContent).toContain("Attached 0 of 1 references. Maximum 1 reference; 1 not added.");
    expect(dialog.querySelector('[role="option"][aria-selected="true"]')?.textContent).toContain("rejected.png");
    await act(async () => [...dialog.querySelectorAll("button")].find((button) => button.textContent === "Done").click());
    await act(async () => container.querySelector('[aria-label="Remove Image 1"]').click());
    await act(async () => container.querySelector('[aria-label="Add references to item_0001.png"]').click());
    const nextDialog = document.body.querySelector('.dataset-add-modal');
    await act(async () => [...nextDialog.querySelectorAll('[role="tab"]')].find((tab) => tab.textContent === "Asset Library").click());
    const rejected = [...nextDialog.querySelectorAll('[role="option"]')].find((option) => option.textContent.includes("rejected.png"));
    expect(rejected).toBeTruthy();
    await act(async () => rejected.click());
    await act(async () => [...nextDialog.querySelectorAll("button")].find((button) => button.textContent.trim() === "Add 1").click());
    expect(document.body.querySelector('.dataset-add-modal')).toBeNull();
    expect(container.textContent).toContain("1 / 1");
  });

  it("preserves ordered references when dedupe rekeys a newly uploaded target between its two saves (sc-24163)", async () => {
    const initialDataset = {
      id: "dataset-a",
      name: "Portrait Set",
      version: 3,
      items: [
        {
          id: "item_keep",
          assetId: "asset-a",
          displayName: "Mira.png",
          caption: { text: "keep", source: "manual", triggerWords: [] },
        },
        {
          id: "item_duplicate",
          assetId: "asset-b",
          displayName: "Mira duplicate.png",
          caption: { text: "duplicate", source: "manual", triggerWords: [] },
        },
      ],
    };
    const uploadDatasetItem = vi.fn(async (file) => ({
      id: `upload-${file.name}`,
      displayName: file.name,
      file: { path: `training/uploads/${file.name}`, mimeType: "image/png" },
    }));
    const updateDataset = vi.fn(async (datasetId, payload) => {
      const version = updateDataset.mock.calls.length === 1 ? 4 : 5;
      return {
        id: datasetId,
        name: payload.name,
        version,
        items: payload.items.map((item) => {
          if (item.assetId === "asset-a") return { ...item, id: "item_keep" };
          if (item.assetId === "asset-b") return { ...item, id: "item_duplicate" };
          if (item.id === "item_target") return item;
          return {
            ...item,
            id: "item_target",
            path: "images/item_target.png",
            references: item.references?.map((reference, index) => ({
              ...reference,
              path: `references/item_target/${index + 1}.png`,
            })),
          };
        }),
      };
    });
    const loadReadiness = vi.fn(async () => ({
      gate: "needs_attention",
      subScores: { technical: 0.8 },
      counts: { info: 0, warn: 1, fatal: 0 },
      itemCount: 2,
      items: [],
      datasetFlags: [],
      duplicateRemoval: { groups: [{ keep: "item_keep", remove: ["item_duplicate"] }] },
    }));
    const editTarget = {
      ...zImageTrainingTarget,
      id: "qwen_image_edit_lora",
      baseModel: "qwen_image_2_1",
      limits: { ...zImageTrainingTarget.limits, maxReferenceImages: 10 },
    };

    root = createRoot(container);
    await act(async () => {
      root.render(
        withTrainingDataSetsLibraryContext({
          activeProject: { id: "project-a", name: "Project A" },
          assets: [
            { id: "asset-a", type: "image", displayName: "Mira.png", file: { path: "assets/images/Mira.png", mimeType: "image/png" } },
            { id: "asset-b", type: "image", displayName: "Mira duplicate.png", file: { path: "assets/images/Mira-duplicate.png", mimeType: "image/png" } },
          ],
          datasets: [{ id: "dataset-a", name: "Portrait Set", modality: "image", itemCount: 2 }],
          loadDataset: vi.fn(async () => initialDataset),
          loadReadiness,
          trainingTargets: [editTarget],
          updateDataset,
          uploadDatasetItem,
        }),
      );
    });
    await openPortraitSet();
    await settle();

    await openAddImages();
    const targetInput = document.body.querySelector(".dataset-add-dropzone input[type=file]");
    await act(async () => {
      Object.defineProperty(targetInput, "files", {
        configurable: true,
        value: [new File([new Uint8Array([1])], "target.png", { type: "image/png" })],
      });
      targetInput.dispatchEvent(new window.Event("change", { bubbles: true }));
    });
    await settle();
    await act(async () => {
      [...document.body.querySelectorAll("button")].find((button) => button.textContent === "Close").click();
    });
    await chooseMenuItem(document.body, "Tools", "Edit pairs");

    await act(async () => {
      document.body.querySelector('[aria-label="Add references to target.png"]').click();
    });
    const referenceInput = document.body.querySelector(".dataset-add-dropzone input[type=file]");
    await act(async () => {
      Object.defineProperty(referenceInput, "files", {
        configurable: true,
        value: [
          new File([new Uint8Array([2])], "before.png", { type: "image/png" }),
          new File([new Uint8Array([3])], "style.png", { type: "image/png" }),
        ],
      });
      referenceInput.dispatchEvent(new window.Event("change", { bubbles: true }));
    });
    await settle();

    await reviewDoctorFindings();
    await act(async () => {
      [...document.body.querySelectorAll("button")]
        .find((button) => button.textContent.includes("Remove 1 duplicate"))
        .click();
    });
    await settle();

    expect(updateDataset).toHaveBeenCalledTimes(2);
    expect(updateDataset.mock.calls[0][1].items.find((item) => item.path === "training/uploads/target.png")?.references)
      .toEqual([
        { path: "training/uploads/before.png", displayName: "before.png" },
        { path: "training/uploads/style.png", displayName: "style.png" },
      ]);
    expect(updateDataset.mock.calls[1][1].items).toEqual([
      expect.objectContaining({ id: "item_keep", assetId: "asset-a" }),
      expect.objectContaining({
        id: "item_target",
        path: "training/datasets/dataset-a/images/item_target.png",
        references: [
          { path: "training/datasets/dataset-a/references/item_target/1.png", displayName: "before.png" },
          { path: "training/datasets/dataset-a/references/item_target/2.png", displayName: "style.png" },
        ],
      }),
    ]);
  });

  it.each([false, true])("handles caption completion with unsaved edits=%s", async (dirty) => {
    let completed = false;
    const original = singleItemDataset();
    original.items[0].caption.text = "";
    const generated = { text: "A person wearing a red jacket.", source: "auto", triggerWords: [], mode: "subjectOnly" };
    const loadDataset = vi.fn(async () => completed
      ? { ...original, version: 4, items: original.items.map((item) => ({ ...item, caption: generated })) }
      : original);
    const updateDataset = vi.fn(async (id, payload) => ({ ...original, ...payload, id, version: 5 }));
    const refreshDatasets = vi.fn(async () => []);
    const context = (jobs) => withTrainingDataSetsLibraryContext({
      activeProject: { id: "project-a", name: "Project A" },
      assets: [{ id: "asset-a", type: "image", displayName: "Mira.png", file: { path: "assets/images/Mira.png", mimeType: "image/png" } }],
      datasets: [{ id: "dataset-a", name: "Portrait Set", modality: "image", itemCount: 1 }],
      jobs,
      loadDataset,
      updateDataset,
      onRefreshDatasets: refreshDatasets,
    });
    root = createRoot(container);
    await act(async () => root.render(context([])));
    await openPortraitSet();
    if (dirty) await changeField(field(container, "Dataset name"), "Renamed portraits");

    completed = true;
    const jobs = [{
      id: "caption-completed", type: "training_caption", status: "completed", projectId: "project-a",
      payload: { datasetId: "dataset-a" }, result: { captionedItemCount: 1 },
    }];
    await act(async () => root.render(context(jobs)));
    await settle();

    if (dirty) {
      expect(field(container, "Dataset name").value).toBe("Renamed portraits");
      expect(loadDataset).toHaveBeenCalledTimes(1);
      await act(async () => {
        [...container.querySelectorAll("button")].find((button) => button.textContent === "Save dataset").click();
      });
      await settle();
      expect(updateDataset).toHaveBeenCalledWith("dataset-a", expect.objectContaining({
        name: "Renamed portraits", preserveCaptionItemIds: ["item_0001"],
      }));
    } else {
      expect(container.querySelector(".training-caption-card-text").value).toBe(generated.text);
      expect(container.textContent).toContain("Captioning completed for 1 image.");
      expect(refreshDatasets).toHaveBeenCalledTimes(1);
      expect(loadDataset).toHaveBeenCalledTimes(2);
    }
    const refreshCount = refreshDatasets.mock.calls.length;
    expect(refreshCount).toBeGreaterThan(0);
    await act(async () => root.render(context([...jobs])));
    await settle();
    expect(updateDataset).toHaveBeenCalledTimes(dirty ? 1 : 0);
    if (!dirty) {
      expect(refreshDatasets).toHaveBeenCalledTimes(refreshCount);
      // An older-created job completing later must not be hidden by the handled job at index 0.
      await act(async () => root.render(context([
        ...jobs,
        { ...jobs[0], id: "older-caption-completed-later" },
      ])));
      await settle();
      expect(refreshDatasets).toHaveBeenCalledTimes(2);
      expect(loadDataset).toHaveBeenCalledTimes(3);
    }
  });

  it("queues a caption job for all images via the caption dialog (sc-2025)", async () => {
    const updateDataset = vi.fn(async (datasetId, payload) => ({ id: datasetId, name: payload.name, version: 4, items: singleItemDataset().items }));
    const createCaptionJob = vi.fn(async () => ({ id: "job-caption-1", type: "training_caption" }));
    root = createRoot(container);
    await act(async () => {
      root.render(
        withTrainingDataSetsLibraryContext({
          activeProject: { id: "project-a", name: "Project A" },
          assets: [{ id: "asset-a", type: "image", displayName: "Mira.png", file: { path: "assets/images/Mira.png", mimeType: "image/png" } }],
          createCaptionJob,
          datasets: [{ id: "dataset-a", name: "Portrait Set", modality: "image", itemCount: 1 }],
          loadDataset: vi.fn(async () => singleItemDataset()),
          updateDataset,
        }),
      );
    });
    await openPortraitSet();

    await chooseMenuItem(document.body, "Caption", "Caption all images…");
    // The dialog prefills the character name from the dataset.
    expect(field(document.body, "Character name").value).toBe("Portrait Set");
    await act(async () => {
      [...document.body.querySelectorAll(".dataset-caption-footer button")].find((button) => button.textContent.startsWith("Caption")).click();
    });
    await settle();

    expect(createCaptionJob).toHaveBeenCalledWith("dataset-a", expect.objectContaining({ captioner: "joy_caption" }));
    expect(createCaptionJob.mock.calls[0][1].itemIds).toBeUndefined();
    // The default mode sends the full-scene prompt the dialog built.
    expect(createCaptionJob.mock.calls[0][1].mode).toBe("default");
    // The seeded trigger words (the dataset name) ride every mode (sc-24829).
    expect(createCaptionJob.mock.calls[0][1].triggerWords).toEqual(["Portrait Set"]);
    expect(createCaptionJob.mock.calls[0][1].options.captionPrompt).not.toBe("");
    expect(container.textContent).toContain("Caption job queued (job-caption-1)");
  });

  // sc-24829: the chosen caption mode reaches the job request; a non-default mode sends no prompt
  // (subject-only uses the worker's own; trigger-only runs no captioner).
  it.each(["subjectOnly", "triggerOnly"])("queues a %s caption job without a caller prompt", async (mode) => {
    const updateDataset = vi.fn(async (datasetId, payload) => ({ id: datasetId, name: payload.name, version: 4, items: singleItemDataset().items }));
    const createCaptionJob = vi.fn(async () => ({ id: "job-caption-mode", type: "training_caption" }));
    root = createRoot(container);
    await act(async () => {
      root.render(
        withTrainingDataSetsLibraryContext({
          activeProject: { id: "project-a", name: "Project A" },
          assets: [{ id: "asset-a", type: "image", displayName: "Mira.png", file: { path: "assets/images/Mira.png", mimeType: "image/png" } }],
          createCaptionJob,
          datasets: [{ id: "dataset-a", name: "Portrait Set", modality: "image", itemCount: 1 }],
          loadDataset: vi.fn(async () => singleItemDataset()),
          updateDataset,
        }),
      );
    });
    await openPortraitSet();

    await chooseMenuItem(document.body, "Caption", "Caption all images…");
    await changeField(field(document.body, "Mode"), mode);
    // The dialog seeds the trigger words from the dataset name; the user's edit is what is sent.
    expect(field(document.body, "Trigger words").value).toBe("Portrait Set");
    await changeField(field(document.body, "Trigger words"), "miraStyle,  red coat ,");
    await act(async () => {
      [...document.body.querySelectorAll(".dataset-caption-footer button")].find((button) => button.textContent.startsWith("Caption")).click();
    });
    await settle();

    expect(createCaptionJob).toHaveBeenCalledTimes(1);
    const payload = createCaptionJob.mock.calls[0][1];
    expect(payload.mode).toBe(mode);
    expect(payload.options.captionPrompt).toBe("");
    expect(payload.triggerWords).toEqual(["miraStyle", "red coat"]);
  });

  it("generates subject masks, reports coverage, and uploads a replacement mask (sc-2126)", async () => {
    const emptyReport = {
      datasetId: "dataset-a",
      total: 1,
      masked: 1,
      empty: 1,
      uploaded: 0,
      items: [{ itemId: "item_0001", hasMask: true, empty: true, source: "auto", maskPath: "training/datasets/dataset-a/masks/h.png", updatedAt: "t1", revision: "r1" }],
    };
    const uploadedReport = {
      ...emptyReport,
      empty: 0,
      uploaded: 1,
      items: [{ ...emptyReport.items[0], empty: false, source: "upload", updatedAt: "t2" }],
    };
    const loadSubjectMasks = vi.fn(async () => emptyReport);
    const createSubjectMaskJob = vi.fn(async () => ({ id: "job-mask-1", type: "dataset_subject_mask" }));
    const uploadSubjectMask = vi.fn(async () => uploadedReport);
    const removeSubjectMask = vi.fn(async () => ({
      ...uploadedReport,
      masked: 0,
      uploaded: 0,
      items: [{ itemId: "item_0001", hasMask: false, empty: false }],
    }));
    root = createRoot(container);
    await act(async () => {
      root.render(
        withTrainingDataSetsLibraryContext({
          activeProject: { id: "project-a", name: "Project A" },
          assets: [{ id: "asset-a", type: "image", displayName: "Mira.png", file: { path: "assets/images/Mira.png", mimeType: "image/png" } }],
          datasets: [{ id: "dataset-a", name: "Portrait Set", modality: "image", itemCount: 1 }],
          loadDataset: vi.fn(async () => singleItemDataset()),
          updateDataset: vi.fn(async () => singleItemDataset()),
          loadSubjectMasks,
          createSubjectMaskJob,
          uploadSubjectMask,
          removeSubjectMask,
        }),
      );
    });
    await openPortraitSet();

    expect(loadSubjectMasks).toHaveBeenCalledWith("dataset-a", "project-a", expect.anything());
    expect(container.querySelector('[aria-label="Subject mask coverage"]').textContent).toBe("1/1 masked");
    // SW-7468: per-item mask state and the replacement upload live in the Training extras tab.
    await act(async () => {
      [...container.querySelectorAll('[role="tab"]')].find((tab) => tab.textContent === "Training extras").click();
    });
    expect(container.textContent).toContain("No subject in mask");

    await act(async () => {
      [...document.body.querySelectorAll(".dataset-toolbar button")].find((button) => button.textContent === "Subject masks").click();
    });
    await settle();
    expect(createSubjectMaskJob).toHaveBeenCalledWith("dataset-a", {});
    expect(container.textContent).toContain("Subject mask job queued (job-mask-1)");

    const input = container.querySelector('input[aria-label^="Upload subject mask for"]');
    const choose = async (file) => {
      Object.defineProperty(input, "files", { configurable: true, value: [file] });
      await act(async () => {
        input.dispatchEvent(new Event("change", { bubbles: true }));
      });
      await settle();
    };

    // Over the shared 32 MiB limit: refused in the browser, never uploaded.
    const oversized = new File(["x"], "huge.png", { type: "image/png" });
    Object.defineProperty(oversized, "size", { value: 32 * 1024 * 1024 + 1 });
    await choose(oversized);
    expect(uploadSubjectMask).not.toHaveBeenCalled();
    expect(container.querySelector('[role="alert"]').textContent).toContain("32 MiB");

    const mask = new File([new Uint8Array([1])], "mask.png", { type: "image/png" });
    await choose(mask);
    expect(uploadSubjectMask).toHaveBeenCalledWith("dataset-a", "item_0001", mask);
    expect(container.querySelector('table[aria-label="Training extras"]').textContent).toContain("Uploaded");
    expect(container.textContent).not.toContain("No subject in mask");

    // SW-7468: the cell's Remove deletes the mask; the answered report drives coverage.
    await act(async () => {
      container.querySelector('button[aria-label^="Remove subject mask of"]').click();
    });
    await settle();
    expect(removeSubjectMask).toHaveBeenCalledWith("dataset-a", "item_0001");
    expect(container.querySelector('[aria-label="Subject mask coverage"]').textContent).toBe("0/1 masked");
    expect(container.querySelector('button[aria-label^="Remove subject mask of"]')).toBeNull();
    expect(container.textContent).toContain("Subject mask removed from Mira.png.");
  });

  it("removes an item's LTX prepared bundle from its Training extras cell (SW-7468)", async () => {
    const prepared = () => {
      const dataset = singleItemDataset();
      dataset.items[0].ltxPreparedBundlePath = "prepared/item_0001.safetensors";
      return dataset;
    };
    const removeLtxPreparedBundle = vi.fn(async () => ({ ...singleItemDataset(), version: 4 }));
    root = createRoot(container);
    await act(async () => {
      root.render(
        withTrainingDataSetsLibraryContext({
          activeProject: { id: "project-a", name: "Project A" },
          assets: [{ id: "asset-a", type: "image", displayName: "Mira.png", file: { path: "assets/images/Mira.png", mimeType: "image/png" } }],
          datasets: [{ id: "dataset-a", name: "Portrait Set", modality: "image", itemCount: 1 }],
          loadDataset: vi.fn(async () => prepared()),
          updateDataset: vi.fn(async () => prepared()),
          removeLtxPreparedBundle,
        }),
      );
    });
    await openPortraitSet();
    await act(async () => {
      [...container.querySelectorAll('[role="tab"]')].find((tab) => tab.textContent === "Training extras").click();
    });
    const table = () => container.querySelector('table[aria-label="Training extras"]');
    const coverage = () => [...table().querySelectorAll(".dataset-extras-coverage td")].map((cell) => cell.textContent);
    expect(coverage()).toEqual(["1 / 1"]);
    expect(table().textContent).toContain("Prepared");

    await act(async () => {
      container.querySelector('button[aria-label^="Remove LTX prepared bundle of"]').click();
    });
    await settle();
    expect(removeLtxPreparedBundle).toHaveBeenCalledWith("dataset-a", "item_0001");
    // The bundle is gone from the saved item; its column stays for this visit, now offering Attach….
    expect(table().textContent).not.toContain("Prepared");
    expect(coverage()).toEqual(["0 / 1"]);
    expect(document.activeElement).toBe(container.querySelector('button[aria-label="Upload LTX prepared bundle for Mira.png"]'));
    expect(container.textContent).toContain("Prepared LTX bundle removed from Mira.png.");
  });

  it("keeps unsaved captions and images when an LTX bundle is removed and a depth map attached (SW-7468)", async () => {
    const prepared = () => {
      const dataset = singleItemDataset();
      dataset.items[0].ltxPreparedBundlePath = "prepared/item_0001.safetensors";
      dataset.items[0].ltxPreparedBundleSize = 1024;
      return dataset;
    };
    // Each immediate action answers with the server's dataset: newer version, only that change.
    const removeLtxPreparedBundle = vi.fn(async () => ({ ...singleItemDataset(), version: 4 }));
    const withDepth = { ...singleItemDataset(), version: 5 };
    withDepth.items[0].irisDepth = { path: "sidecars/item_0001.depth.npy" };
    const sidecarCalls = [];
    const baseFetch = global.fetch.getMockImplementation();
    global.fetch.mockImplementation((url, options = {}) => {
      const path = new URL(url).pathname;
      if (path.includes("/iris-sidecar/")) {
        sidecarCalls.push({ path, method: options.method });
        return Promise.resolve(response(withDepth));
      }
      return baseFetch(url, options);
    });
    const updateDataset = vi.fn(async (datasetId, payload) => ({ id: datasetId, name: payload.name, version: 6, items: payload.items }));
    root = createRoot(container);
    await act(async () => {
      root.render(
        withTrainingDataSetsLibraryContext({
          activeProject: { id: "project-a", name: "Project A" },
          assets: [
            { id: "asset-a", type: "image", displayName: "Mira.png", file: { path: "assets/images/Mira.png", mimeType: "image/png" } },
            { id: "asset-b", type: "image", displayName: "Lena.png", file: { path: "assets/images/Lena.png", mimeType: "image/png" } },
          ],
          datasets: [{ id: "dataset-a", name: "Portrait Set", modality: "image", itemCount: 1 }],
          loadDataset: vi.fn(async () => prepared()),
          updateDataset,
          removeLtxPreparedBundle,
        }),
      );
    });
    await openPortraitSet();

    // Unsaved: a caption edit and an added library image.
    await changeField(document.body.querySelector('[data-caption-id="asset-a"] .training-caption-card-text'), "mira, edited");
    await openAddImages("From the library…");
    await act(async () => {
      [...document.body.querySelectorAll(".dataset-add-card")].find((card) => card.textContent.includes("Lena")).click();
    });
    await act(async () => {
      document.body.querySelector(".dataset-add-footer button.primary-action").click();
    });
    const tab = (label) => [...container.querySelectorAll('[role="tab"]')].find((node) => node.textContent === label);
    const assertDraftsKept = async () => {
      await act(async () => tab("Images & captions").click());
      expect([...new Set([...container.querySelectorAll("[data-caption-id]")].map((node) => node.dataset.captionId))]).toEqual(["asset-a", "asset-b"]);
      expect(container.querySelector('[data-caption-id="asset-a"] .training-caption-card-text').value).toBe("mira, edited");
      expect(container.textContent).toContain("Unsaved changes");
      await act(async () => tab("Training extras").click());
    };
    await assertDraftsKept();

    // Remove the LTX bundle, then attach a depth map, each applied at once.
    await act(async () => {
      container.querySelector('button[aria-label="Remove LTX prepared bundle of Mira.png"]').click();
    });
    await settle();
    expect(removeLtxPreparedBundle).toHaveBeenCalledWith("dataset-a", "item_0001");
    await assertDraftsKept();
    await act(async () => {
      [...container.querySelectorAll(".dataset-extras-toggle")].find((node) => node.textContent === "Depth map · Iris depth").click();
    });
    await act(async () => {
      container.querySelector('[data-extras-cell="asset-a:depth"] button').click();
    });
    await act(async () => setFileInput(document.body.querySelector('input[aria-label="Depth map for Mira.png"]'), [new File(["d"], "Mira.npy")]));
    await settle();
    expect(sidecarCalls).toEqual([{ path: "/api/v1/projects/project-a/training/datasets/dataset-a/items/item_0001/iris-sidecar/depth", method: "POST" }]);
    await act(async () => [...document.body.querySelectorAll('[role="dialog"] button')].find((node) => node.textContent === "Done").click());
    await assertDraftsKept();
    expect(container.querySelector('[data-extras-cell="asset-a:depth"]').textContent).toContain(".npy");

    // Save sends the drafts; the removed bundle stays removed and the attached depth map stays.
    await act(async () => {
      [...document.body.querySelectorAll("button")].find((button) => button.textContent === "Save dataset").click();
    });
    expect(updateDataset).toHaveBeenCalledTimes(1);
    const [, payload] = updateDataset.mock.calls[0];
    expect(payload.items).toHaveLength(2);
    expect(payload.items[0]).toEqual(expect.objectContaining({
      id: "item_0001",
      caption: expect.objectContaining({ text: "mira, edited" }),
      irisDepth: { path: "sidecars/item_0001.depth.npy" },
    }));
    for (const field of ["ltxPreparedBundlePath", "ltxPreparedBundleSize", "ltxPreparedBundleSha256"]) {
      expect(payload.items[0]).not.toHaveProperty(field);
    }
    expect(payload.items[1]).toEqual(expect.objectContaining({ assetId: "asset-b", displayName: "Lena.png" }));
  });

  it("re-captions a single image with the itemIds filter (sc-2025)", async () => {
    const updateDataset = vi.fn(async (datasetId, payload) => ({ id: datasetId, name: payload.name, version: 4, items: singleItemDataset().items }));
    const createCaptionJob = vi.fn(async () => ({ id: "job-caption-2", type: "training_caption" }));
    root = createRoot(container);
    await act(async () => {
      root.render(
        withTrainingDataSetsLibraryContext({
          activeProject: { id: "project-a", name: "Project A" },
          assets: [{ id: "asset-a", type: "image", displayName: "Mira.png", file: { path: "assets/images/Mira.png", mimeType: "image/png" } }],
          createCaptionJob,
          datasets: [{ id: "dataset-a", name: "Portrait Set", modality: "image", itemCount: 1 }],
          loadDataset: vi.fn(async () => singleItemDataset()),
          updateDataset,
        }),
      );
    });
    await openPortraitSet();

    await act(async () => {
      document.body.querySelector('.training-caption-card button[aria-label^="Re-caption"]').click();
    });
    await act(async () => {
      [...document.body.querySelectorAll(".dataset-caption-footer button")].find((button) => button.textContent.startsWith("Re-caption")).click();
    });
    await settle();

    expect(createCaptionJob).toHaveBeenCalledWith(
      "dataset-a",
      expect.objectContaining({ itemIds: ["item_0001"], recaption: true }),
    );
  });

  // SW-7471: the caption-mismatch re-caption names its set "mismatched", including when a stale
  // Doctor report names only items the saved dataset no longer has.
  it("refuses a mismatched re-caption whose items left the dataset", async () => {
    const updateDataset = vi.fn(async (datasetId, payload) => ({ id: datasetId, name: payload.name, version: 4, items: singleItemDataset().items }));
    const createCaptionJob = vi.fn(async () => ({ id: "job-caption-3", type: "training_caption" }));
    const loadReadiness = vi.fn(async () => ({
      gate: "needs_attention", counts: { info: 0, warn: 1, fatal: 0 }, itemCount: 1,
      items: [{ itemId: "item_gone", flags: [{ check: "caption_alignment", severity: "warn", value: 0.1, threshold: 0.2 }] }],
    }));
    root = createRoot(container);
    await act(async () => {
      root.render(
        withTrainingDataSetsLibraryContext({
          activeProject: { id: "project-a", name: "Project A" },
          assets: [{ id: "asset-a", type: "image", displayName: "Mira.png", file: { path: "assets/images/Mira.png", mimeType: "image/png" } }],
          createCaptionJob,
          datasets: [{ id: "dataset-a", name: "Portrait Set", modality: "image", itemCount: 1 }],
          loadDataset: vi.fn(async () => singleItemDataset()),
          loadReadiness,
          updateDataset,
        }),
      );
    });
    await openPortraitSet();
    await settle();

    await chooseMenuItem(document.body, "Caption", "Re-caption mismatched images…");
    await act(async () => {
      [...document.body.querySelectorAll(".dataset-caption-footer button")].find((button) => button.textContent === "Re-caption mismatched").click();
    });
    await settle();

    expect(createCaptionJob).not.toHaveBeenCalled();
    expect(container.textContent).toContain("No mismatched images to re-caption.");
  });

  it("applies ordered names to the dataset from Tools → Rename files in order (sc-2025)", async () => {
    const updateDataset = vi.fn(async (datasetId, payload) => ({ id: datasetId, name: payload.name, version: 4, items: singleItemDataset().items }));
    const batchRenameDataset = vi.fn(async (datasetId) => ({ ...singleItemDataset(), id: datasetId, version: 5 }));
    root = createRoot(container);
    await act(async () => {
      root.render(
        withTrainingDataSetsLibraryContext({
          activeProject: { id: "project-a", name: "Project A" },
          assets: [{ id: "asset-a", type: "image", displayName: "Mira.png", file: { path: "assets/images/Mira.png", mimeType: "image/png" } }],
          batchRenameDataset,
          datasets: [{ id: "dataset-a", name: "Portrait Set", modality: "image", itemCount: 1 }],
          loadDataset: vi.fn(async () => singleItemDataset()),
          updateDataset,
        }),
      );
    });
    await openPortraitSet();

    await chooseMenuItem(document.body, "Tools", "Rename files in order…");
    // The prefix field moved into this dialog, still seeded from the dataset name.
    expect(field(document.body, "Name prefix").value).toBe("portrait_set");
    await act(async () => {
      [...document.body.querySelectorAll("button")].find((button) => button.textContent.includes("Apply ordered names")).click();
    });
    await settle();

    expect(document.body.querySelector('[aria-labelledby="dataset-rename-files-title"]')).toBeNull();
    expect(batchRenameDataset).toHaveBeenCalledWith(
      "dataset-a",
      expect.objectContaining({
        items: [expect.objectContaining({ itemId: "item_0001", newItemId: "portrait_set_0001", fileStem: "portrait_set_0001" })],
      }),
    );
  });

  it("defaults the training trigger phrase from the selected dataset name until edited", async () => {
    const loadDataset = vi.fn(async () => ({
      id: "dataset-a",
      name: "Portrait Set",
      version: 3,
      items: [
        {
          id: "item_0001",
          assetId: "asset-a",
          path: "images/item_0001.png",
          displayName: "item_0001.png",
          caption: { text: "first portrait", source: "manual", triggerWords: ["oldOne"] },
        },
      ],
    }));

    root = createRoot(container);
    await act(async () => {
      root.render(
        withTrainingStudioContext({
          activeProject: { id: "project-a", name: "Project A" },
          datasets: [{ id: "dataset-a", name: "Portrait Set", modality: "image", itemCount: 1 }],
          gpuOptions: ["auto", "0"],
          loadDataset,
          trainingTargets: [zImageTrainingTarget],
        }),
      );
    });

    await changeField(field(container, "Dataset"), "dataset-a");
    await settle();
    expect(field(container, "Trigger phrase").value).toBe("Portrait Set");

    await changeField(field(container, "Trigger phrase"), "manualTrigger");
    expect(field(container, "Trigger phrase").value).toBe("manualTrigger");
  });

  it("shows active training progress with live sample previews", async () => {
    root = createRoot(container);
    await act(async () => {
      root.render(
        withTrainingStudioContext({
          activeProject: { id: "project-a", name: "Project A" },
          jobs: [
            {
              id: "job-train-1",
              type: "lora_train",
              status: "running",
              stage: "rendering",
              progress: 0.42,
              elapsedSeconds: 31,
              projectId: "project-a",
              requestedGpu: "0",
              payload: { outputName: "Portrait Set LoRA" },
              result: {
                latestTrainingSamples: [
                  { step: 250, prompt: "Portrait Set, studio portrait", relativePath: "loras/lora_1/samples/sample-1.png" },
                  { step: 250, prompt: "Portrait Set, full body", relativePath: "loras/lora_1/samples/sample-2.png" },
                  { step: 250, prompt: "Portrait Set, outdoor", relativePath: "loras/lora_1/samples/sample-3.png" },
                  { step: 250, prompt: "Portrait Set, close-up", relativePath: "loras/lora_1/samples/sample-4.png" },
                ],
              },
            },
          ],
          trainingTargets: [zImageTrainingTarget],
        }),
      );
    });

    expect(container.textContent).toContain("Training in progress");
    expect(container.textContent).toContain("Portrait Set LoRA");
    // The unified WorkerProgressCard renders the stage with title-case via
    // defaultChipLabel ("rendering" -> "Rendering"); same content, different style.
    expect(container.textContent).toContain("Rendering");
    expect([...document.body.querySelectorAll(".worker-progress-card__thumb-media")].map((image) => image.src)).toEqual([
      `${API_BASE_URL}/api/v1/projects/project-a/files/loras/lora_1/samples/sample-1.png?thumbnail=384`,
      `${API_BASE_URL}/api/v1/projects/project-a/files/loras/lora_1/samples/sample-2.png?thumbnail=384`,
      `${API_BASE_URL}/api/v1/projects/project-a/files/loras/lora_1/samples/sample-3.png?thumbnail=384`,
      `${API_BASE_URL}/api/v1/projects/project-a/files/loras/lora_1/samples/sample-4.png?thumbnail=384`,
    ]);
  });

  it("builds a training config snapshot from registry defaults", async () => {
    const loadDataset = vi.fn(async () => ({
      id: "dataset-a",
      name: "Portrait Set",
      version: 5,
      items: [
        {
          id: "item_0001",
          assetId: "asset-a",
          path: "images/item_0001.png",
          displayName: "item_0001.png",
          caption: { text: "mira portrait", source: "manual", triggerWords: ["mira"] },
        },
      ],
    }));
    const createTrainingJob = vi.fn(async () => ({ id: "job_dryrun_1", type: "lora_train", status: "queued" }));

    root = createRoot(container);
    await act(async () => {
      root.render(
        withTrainingStudioContext({
          activeProject: { id: "project-a", name: "Project A" },
          datasets: [{ id: "dataset-a", name: "Portrait Set", modality: "image", itemCount: 1 }],
          gpuOptions: ["auto", "0"],
          loadDataset,
          createTrainingJob,
          trainingTargets: [zImageTrainingTarget],
        }),
      );
    });
    await settle();

    await changeField(field(container, "Dataset"), "dataset-a");
    await settle();
    await changeField(field(container, "Trigger phrase"), "miraStyle");

    expect(field(container, "Target").value).toBe("z_image_turbo_lora");

    // Everything outside the twelve basic plan fields lives in the Advanced
    // disclosure, which unmounts its body while collapsed (sc-10475).
    await openAdvancedSection(container);
    expect(field(container, "Guidance scale").value).toBe("1");
    expect(field(container, "Rank").value).toBe("16");
    expect(field(container, "Precision").value).toBe("bf16");
    expect([...field(container, "Optimizer").options].map((option) => option.value)).toEqual(["adamw8bit", "adamw", "adam", "prodigyopt", "rose"]);
    await changeField(field(container, "Optimizer"), "prodigyopt");
    await changeField(field(container, "Guidance scale"), "1.2");

    await act(async () => {
      [...document.body.querySelectorAll("button")].find((button) => button.textContent === "Start training").click();
    });
    await settle();

    expect(createTrainingJob).toHaveBeenCalledWith(
      expect.objectContaining({
        targetId: "z_image_turbo_lora",
        datasetId: "dataset-a",
        datasetVersion: 5,
        outputName: "Portrait Set LoRA",
        dryRun: false,
        config: expect.objectContaining({
          rank: 16,
          alpha: 16,
          learningRate: 0.0001,
          optimizer: "prodigyopt",
          triggerWord: "miraStyle",
          advanced: expect.objectContaining({
            mixedPrecision: "bf16",
            qualityPreset: "balanced",
            outputScope: "project",
            requestedGpu: "auto",
            sampleSteps: 8,
            sampleGuidanceScale: 1.2,
            samplePrompts: expect.arrayContaining([expect.stringContaining("miraStyle")]),
          }),
        }),
      }),
    );
    expect(container.textContent).toContain("Queued training job");
  });

  it("applies training presets and includes selected preset metadata", async () => {
    const loadDataset = vi.fn(async () => ({
      id: "dataset-a",
      name: "Portrait Set",
      version: 5,
      items: [
        {
          id: "item_0001",
          assetId: "asset-a",
          path: "images/item_0001.png",
          displayName: "item_0001.png",
          caption: { text: "mira portrait", source: "manual", triggerWords: ["mira"] },
        },
      ],
    }));
    const createTrainingJob = vi.fn(async () => ({ id: "job_dryrun_1", type: "lora_train", status: "queued" }));

    root = createRoot(container);
    await act(async () => {
      root.render(
        withTrainingStudioContext({
          activeProject: { id: "project-a", name: "Project A" },
          createTrainingJob,
          datasets: [{ id: "dataset-a", name: "Portrait Set", modality: "image", itemCount: 1 }],
          gpuOptions: ["auto", "0"],
          loadDataset,
          trainingPresets: zImageTrainingPresets,
          trainingTargets: [zImageTrainingTarget],
        }),
      );
    });
    await settle();

    await changeField(field(container, "Dataset"), "dataset-a");
    await settle();

    expect(field(container, "Preset").value).toBe("z_image_turbo_lora.character.adamw8bit.balanced");
    expect(container.textContent).toContain("Character balanced");
    await openAdvancedSection(container);
    await changeField(field(container, "Optimizer"), "prodigyopt");
    expect(field(container, "Preset").value).toBe("z_image_turbo_lora.character.prodigyopt.balanced");
    expect(field(container, "Learning rate").value).toBe("1");
    expect(field(container, "Sample cadence").value).toBe("200");

    await act(async () => {
      [...document.body.querySelectorAll("button")].find((button) => button.textContent === "Start training").click();
    });
    await settle();

    expect(createTrainingJob).toHaveBeenCalledWith(
      expect.objectContaining({
        presetId: "z_image_turbo_lora.character.prodigyopt.balanced",
        presetVersion: 1,
        config: expect.objectContaining({
          learningRate: 1,
          optimizer: "prodigyopt",
          steps: 1600,
          advanced: expect.objectContaining({ sampleEvery: 200 }),
        }),
      }),
    );
  });

  it("swaps the preset when the quality tier changes", async () => {
    const loadDataset = vi.fn(async () => ({
      id: "dataset-a",
      name: "Portrait Set",
      version: 5,
      items: [
        {
          id: "item_0001",
          assetId: "asset-a",
          path: "images/item_0001.png",
          displayName: "item_0001.png",
          caption: { text: "mira portrait", source: "manual", triggerWords: ["mira"] },
        },
      ],
    }));
    const createTrainingJob = vi.fn(async () => ({ id: "job_dryrun_1", type: "lora_train", status: "queued" }));

    root = createRoot(container);
    await act(async () => {
      root.render(
        withTrainingStudioContext({
          activeProject: { id: "project-a", name: "Project A" },
          createTrainingJob,
          datasets: [{ id: "dataset-a", name: "Portrait Set", modality: "image", itemCount: 1 }],
          gpuOptions: ["auto", "0"],
          loadDataset,
          trainingPresets: zImageTrainingPresets,
          trainingTargets: [zImageTrainingTarget],
        }),
      );
    });
    await settle();

    await changeField(field(container, "Dataset"), "dataset-a");
    await settle();

    // The tiers come from the preset registry (the adamw8bit character group ships two),
    // never from the target's limits — so no unreachable value can be offered.
    const quality = field(container, "Quality");
    expect(quality.disabled).toBe(false);
    expect([...quality.options].map((option) => option.value)).toEqual(["balanced", "conservative"]);
    expect([...quality.options].map((option) => option.textContent)).toEqual(["Balanced", "Conservative"]);
    expect(quality.value).toBe("balanced");

    await changeField(quality, "conservative");
    await settle();

    expect(field(container, "Preset").value).toBe("z_image_turbo_lora.character.adamw8bit.conservative");
    expect(container.textContent).toContain("Character conservative");
    await openAdvancedSection(container);
    expect(field(container, "Rank").value).toBe("8");
    expect(field(container, "Learning rate").value).toBe("0.00005");

    await act(async () => {
      [...document.body.querySelectorAll("button")].find((button) => button.textContent === "Start training").click();
    });
    await settle();

    expect(createTrainingJob).toHaveBeenCalledWith(
      expect.objectContaining({
        presetId: "z_image_turbo_lora.character.adamw8bit.conservative",
        presetVersion: 1,
        config: expect.objectContaining({
          rank: 8,
          alpha: 8,
          learningRate: 0.00005,
          advanced: expect.objectContaining({ qualityPreset: "conservative" }),
        }),
      }),
    );
  });

  it("locks the quality picker when the preset group offers a single tier", async () => {
    const loadDataset = vi.fn(async () => ({
      id: "dataset-a",
      name: "Portrait Set",
      version: 5,
      items: [
        {
          id: "item_0001",
          assetId: "asset-a",
          path: "images/item_0001.png",
          displayName: "item_0001.png",
          caption: { text: "mira portrait", source: "manual", triggerWords: ["mira"] },
        },
      ],
    }));

    root = createRoot(container);
    await act(async () => {
      root.render(
        withTrainingStudioContext({
          activeProject: { id: "project-a", name: "Project A" },
          datasets: [{ id: "dataset-a", name: "Portrait Set", modality: "image", itemCount: 1 }],
          gpuOptions: ["auto", "0"],
          loadDataset,
          trainingPresets: zImageTrainingPresets,
          trainingTargets: [zImageTrainingTarget],
        }),
      );
    });
    await settle();

    await changeField(field(container, "Dataset"), "dataset-a");
    await settle();

    // Prodigy ships one character preset, so its group has no alternative tier to offer.
    await openAdvancedSection(container);
    await changeField(field(container, "Optimizer"), "prodigyopt");
    await settle();

    expect(field(container, "Preset").value).toBe("z_image_turbo_lora.character.prodigyopt.balanced");
    const quality = field(container, "Quality");
    expect(quality.disabled).toBe(true);
    expect([...quality.options].map((option) => option.value)).toEqual(["balanced"]);
  });

  it("submits the selected de-distill adapter version for Z-Image-Turbo", async () => {
    const loadDataset = vi.fn(async () => ({
      id: "dataset-a",
      name: "Portrait Set",
      version: 5,
      items: [
        {
          id: "item_0001",
          assetId: "asset-a",
          path: "images/item_0001.png",
          displayName: "item_0001.png",
          caption: { text: "mira portrait", source: "manual", triggerWords: ["mira"] },
        },
      ],
    }));
    const createTrainingJob = vi.fn(async () => ({ id: "job_dryrun_1", type: "lora_train", status: "queued" }));

    root = createRoot(container);
    await act(async () => {
      root.render(
        withTrainingStudioContext({
          activeProject: { id: "project-a", name: "Project A" },
          createTrainingJob,
          datasets: [{ id: "dataset-a", name: "Portrait Set", modality: "image", itemCount: 1 }],
          gpuOptions: ["auto", "0"],
          loadDataset,
          trainingPresets: zImageTrainingPresets,
          trainingTargets: [zImageTrainingTarget],
        }),
      );
    });
    await settle();

    await changeField(field(container, "Dataset"), "dataset-a");
    await settle();

    // The selector appears for Z-Image-Turbo and normalizes the preset's legacy
    // "v2-default" value to "v2".
    await openAdvancedSection(container);
    const adapterSelect = field(container, "De-distill adapter");
    expect(adapterSelect).toBeTruthy();
    expect(adapterSelect.value).toBe("v2");

    await changeField(adapterSelect, "v1");

    await act(async () => {
      [...document.body.querySelectorAll("button")].find((button) => button.textContent === "Start training").click();
    });
    await settle();

    // The repo + chosen version must reach config.advanced — the worker only fuses
    // the de-distill adapter when trainingAdapterRepo is present.
    expect(createTrainingJob).toHaveBeenCalledWith(
      expect.objectContaining({
        config: expect.objectContaining({
          advanced: expect.objectContaining({
            trainingAdapterRepo: "ostris/zimage_turbo_training_adapter",
            trainingAdapterVersion: "v1",
          }),
        }),
      }),
    );
  });

  // The "Customized: …" chip is gone (sc-10492), but the tracking behind it still
  // matters: once a field is hand-edited, switching Optimizer must NOT silently swap
  // the preset out from under the edit.
  it("stops the optimizer from re-applying a preset once a field is hand-edited", async () => {
    root = createRoot(container);
    await act(async () => {
      root.render(
        withTrainingStudioContext({
          activeProject: { id: "project-a", name: "Project A" },
          datasets: [{ id: "dataset-a", name: "Portrait Set", modality: "image", itemCount: 1 }],
          trainingPresets: zImageTrainingPresets,
          trainingTargets: [zImageTrainingTarget],
        }),
      );
    });
    await settle();

    await openAdvancedSection(container);
    await changeField(field(container, "Rank"), "24");
    await changeField(field(container, "Optimizer"), "prodigyopt");

    // Without the edit this swaps to `…character.prodigyopt.balanced` (LR 1, 1600 steps).
    expect(field(container, "Preset").value).toBe("z_image_turbo_lora.character.adamw8bit.balanced");
    expect(field(container, "Rank").value).toBe("24");
    expect(field(container, "Learning rate").value).toBe("0.0001");
  });

  it("queues a training job from the configure tab", async () => {
    const loadDataset = vi.fn(async () => ({
      id: "dataset-a",
      name: "Portrait Set",
      version: 5,
      items: [
        {
          id: "item_0001",
          assetId: "asset-a",
          path: "images/item_0001.png",
          displayName: "item_0001.png",
          caption: { text: "mira portrait", source: "manual", triggerWords: ["mira"] },
        },
      ],
    }));
    const createTrainingJob = vi.fn(async () => ({ id: "job_dryrun_1", type: "lora_train", status: "queued" }));

    root = createRoot(container);
    await act(async () => {
      root.render(
        withTrainingStudioContext({
          activeProject: { id: "project-a", name: "Project A" },
          createTrainingJob,
          datasets: [{ id: "dataset-a", name: "Portrait Set", modality: "image", itemCount: 1 }],
          gpuOptions: ["auto", "0"],
          loadDataset,
          trainingTargets: [zImageTrainingTarget],
        }),
      );
    });
    await settle();

    await changeField(field(container, "Dataset"), "dataset-a");
    await settle();
    await changeField(field(container, "Trigger phrase"), "miraStyle");

    await act(async () => {
      [...document.body.querySelectorAll("button")].find((button) => button.textContent === "Start training").click();
    });
    await settle();

    expect(createTrainingJob).toHaveBeenCalledWith(
      expect.objectContaining({
        targetId: "z_image_turbo_lora",
        datasetId: "dataset-a",
        datasetVersion: 5,
        outputName: "Portrait Set LoRA",
        dryRun: false,
        config: expect.objectContaining({ rank: 16, triggerWord: "miraStyle" }),
      }),
    );
    expect(container.textContent).toContain("Queued training job job_dryrun_1");
  });

  it("keeps config edits when GPU options are recomputed", async () => {
    const loadDataset = vi.fn(async () => ({
      id: "dataset-a",
      name: "Portrait Set",
      version: 5,
      items: [
        {
          id: "item_0001",
          assetId: "asset-a",
          path: "images/item_0001.png",
          displayName: "item_0001.png",
          caption: { text: "mira portrait", source: "manual", triggerWords: ["mira"] },
        },
      ],
    }));

    function render(gpuOptions) {
      root.render(
        withTrainingStudioContext({
          activeProject: { id: "project-a", name: "Project A" },
          datasets: [{ id: "dataset-a", name: "Portrait Set", modality: "image", itemCount: 1 }],
          gpuOptions,
          loadDataset,
          trainingTargets: [zImageTrainingTarget],
        }),
      );
    }

    root = createRoot(container);
    await act(async () => {
      render(["auto", "0"]);
    });
    await settle();
    await changeField(field(container, "Dataset"), "dataset-a");
    await settle();
    await changeField(field(container, "Trigger phrase"), "miraStyle");
    await openAdvancedSection(container);
    await changeField(field(container, "Rank"), "24");
    await changeField(field(container, "Requested GPU"), "0");

    await act(async () => {
      render(["auto", "0"]);
    });
    await settle();

    expect(field(container, "Trigger phrase").value).toBe("miraStyle");
    expect(field(container, "Rank").value).toBe("24");
    expect(field(container, "Requested GPU").value).toBe("0");

    await act(async () => {
      render(["auto"]);
    });
    await settle();

    expect(field(container, "Trigger phrase").value).toBe("miraStyle");
    expect(field(container, "Rank").value).toBe("24");
    expect(field(container, "Requested GPU").value).toBe("auto");
  });

  it("blocks job submission until required fields are valid", async () => {
    const loadDataset = vi.fn(async () => ({
      id: "dataset-a",
      name: "Portrait Set",
      version: 5,
      items: [
        {
          id: "item_0001",
          assetId: "asset-a",
          path: "images/item_0001.png",
          displayName: "item_0001.png",
          caption: { text: "mira portrait", source: "manual", triggerWords: ["mira"] },
        },
      ],
    }));
    const createTrainingJob = vi.fn();

    root = createRoot(container);
    await act(async () => {
      root.render(
        withTrainingStudioContext({
          activeProject: { id: "project-a", name: "Project A" },
          datasets: [{ id: "dataset-a", name: "Portrait Set", modality: "image", itemCount: 1 }],
          loadDataset,
          createTrainingJob,
          trainingTargets: [zImageTrainingTarget],
        }),
      );
    });
    await settle();

    // Unfilled fields are `requirement`s: silent, just the pill + a disabled button.
    // ("Select a saved dataset" is still on the page — it's the Dataset select's
    // placeholder option — so assert on the chip-only copy instead.)
    expect(container.querySelector(".ready-pill").textContent).toBe("Needs input");
    expect(container.textContent).not.toContain("Add a trigger phrase");
    expect(container.querySelector(".validation-chips")).toBeNull();
    expect([...document.body.querySelectorAll("button")].find((button) => button.textContent === "Start training").disabled).toBe(true);

    await changeField(field(container, "Dataset"), "dataset-a");
    await settle();
    await changeField(field(container, "Trigger phrase"), "miraStyle");
    await changeField(field(container, "Checkpoint cadence"), "");

    // Clearing a valid number is an `error` — the form shows nothing, so say why (sc-10501).
    const submitButton = [...document.body.querySelectorAll("button")].find((button) => button.textContent === "Start training");
    expect(container.querySelector(".ready-pill").textContent).toBe("Needs input");
    expect(container.querySelector(".validation-chips")).toBeTruthy();
    expect(container.textContent).toContain("Checkpoint cadence must be greater than zero");
    expect(submitButton.disabled).toBe(true);
    // ...and the chip names a field, so that field is outlined (epic 10644, R5). This is the
    // only assertion that exercises the whole chain: rule → summarize → invalidProps → DOM.
    expect(field(container, "Checkpoint cadence").getAttribute("aria-invalid")).toBe("true");

    await act(async () => {
      submitButton.click();
    });
    await settle();

    expect(createTrainingJob).not.toHaveBeenCalled();
  });

});
