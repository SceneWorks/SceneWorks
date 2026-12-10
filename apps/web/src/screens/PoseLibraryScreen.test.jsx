import React, { act } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { click, mountRoot, unmountRoot } from "../testUtils/dom.js";

// Control the mocked API: GET /assets returns `poseAssets`, mutations resolve and are
// recorded in `apiCalls`.
const apiCalls = [];
let poseAssets = [];

// Desktop-safe confirm (sc-11971): mocked so the explicit-discard guard is deterministic
// and observable. Defaults to "confirm"; individual tests flip it to "cancel".
const { appConfirmMock } = vi.hoisted(() => ({ appConfirmMock: vi.fn(async () => true) }));
vi.mock("../appConfirm.jsx", () => ({ appConfirm: appConfirmMock }));

vi.mock("../api.js", async (importOriginal) => {
  const actual = await importOriginal();
  return {
    ...actual, // keep API_BASE_URL / eventUrl / isAbortError for assetMedia etc.
    apiFetch: vi.fn(async (path, _token, options = {}) => {
      const method = options.method ?? "GET";
      apiCalls.push({ path, method, body: options.body });
      if (method === "GET" && path.includes("/assets")) {
        return poseAssets;
      }
      if (method === "POST" && path === "/api/v1/jobs") {
        return { id: "job_pose_1", status: "queued" };
      }
      if (method === "POST" && path === "/api/v1/poses/sources") {
        return { sources: [{ path: "/data/cache/pose-uploads/upload-x.png", displayName: "photo.png" }] };
      }
      return {};
    }),
  };
});

import { apiFetch } from "../api.js";
import { AppContext } from "../context/AppContext.js";
import { PoseLibraryScreen } from "./PoseLibraryScreen.jsx";

function poseAsset(overrides = {}) {
  return {
    id: "asset_pose_1",
    projectId: "project_global_poses",
    type: "pose",
    displayName: "Arm Raised",
    tags: ["dynamic"],
    file: { path: "assets/poses/asset_pose_1.png", mimeType: "image/png", width: 768, height: 1280 },
    url: "/api/v1/projects/project_global_poses/files/assets/poses/asset_pose_1.png",
    status: { favorite: false, rating: 0, rejected: false, trashed: false },
    pose: { category: "dance", keypoints: [[0.5, 0.1]] },
    recipe: {},
    lineage: {},
    ...overrides,
  };
}

describe("PoseLibraryScreen", () => {
  let container;
  let root;

  beforeEach(async () => {
    global.IS_REACT_ACT_ENVIRONMENT = true;
    apiCalls.length = 0;
    poseAssets = [];
    ({ container, root } = mountRoot());
  });

  afterEach(async () => {
    await unmountRoot(root, container);
    vi.clearAllMocks();
  });

  async function render() {
    await act(async () => {
      root.render(
        <AppContext.Provider value={{ token: "test-token" }}>
          <PoseLibraryScreen />
        </AppContext.Provider>,
      );
    });
    await act(async () => {}); // flush the refresh() effect
  }

  it("keeps a replacement refresh loading when an aborted request resolves late", async () => {
    let resolveFirst;
    let resolveSecond;
    vi.mocked(apiFetch)
      .mockImplementationOnce(() => new Promise((resolve) => { resolveFirst = resolve; }))
      .mockImplementationOnce(() => new Promise((resolve) => { resolveSecond = resolve; }));
    await act(async () => root.render(<AppContext.Provider value={{ token: "first" }}><PoseLibraryScreen /></AppContext.Provider>));
    await act(async () => root.render(<AppContext.Provider value={{ token: "second" }}><PoseLibraryScreen /></AppContext.Provider>));
    await act(async () => resolveFirst([poseAsset({ displayName: "Stale" })]));
    expect(container.textContent).toContain("Loading poses");
    expect(container.textContent).not.toContain("Stale");
    await act(async () => resolveSecond([poseAsset({ displayName: "Current" })]));
    expect(container.textContent).toContain("Current");
  });

  it("fetches reserved-project poses and groups them by category", async () => {
    poseAssets = [poseAsset()];
    await render();
    expect(apiCalls[0].path).toContain("/api/v1/projects/project_global_poses/assets");
    expect(container.textContent).toContain("Arm Raised");
    expect(container.textContent).toContain("dance");
  });

  it("shows an empty state when there are no saved poses", async () => {
    poseAssets = [];
    await render();
    expect(container.textContent).toContain("No saved poses yet");
  });

  it("discards a selected pose against the reserved project", async () => {
    poseAssets = [poseAsset()];
    await render();
    const tile = [...document.body.querySelectorAll("button")].find((b) => b.textContent.includes("Arm Raised"));
    await click(tile);
    const discard = [...document.body.querySelectorAll("button")].find((b) => b.textContent.trim() === "Discard");
    expect(discard).toBeTruthy();
    await click(discard);
    expect(
      apiCalls.some((c) => c.method === "DELETE" && c.path === "/api/v1/projects/project_global_poses/assets/asset_pose_1"),
    ).toBe(true);
  });

  it("opens a pose in the shared fullscreen preview on double-click", async () => {
    poseAssets = [poseAsset()];
    await render();
    const tile = [...document.body.querySelectorAll("button")].find((b) => b.textContent.includes("Arm Raised"));
    await act(async () => {
      tile.dispatchEvent(new window.MouseEvent("dblclick", { bubbles: true }));
    });
    expect(document.body.querySelector(".preview-modal")).toBeTruthy();
  });

  it("switches to the Create tab", async () => {
    poseAssets = [poseAsset()];
    await render();
    const createTab = document.body.querySelector("#pose-library-tab-create");
    await click(createTab);
    expect(document.body.querySelector("#pose-library-panel-poses").hidden).toBe(true);
    expect(document.body.querySelector("#pose-library-panel-create").hidden).toBe(false);
  });
});

const libAsset = {
  id: "asset_lib_1",
  type: "image",
  displayName: "Photo",
  origin: "upload",
  status: { trashed: false },
  file: { path: "assets/images/p.png", mimeType: "image/png" },
  url: "/api/v1/projects/project_1/files/assets/images/p.png",
};

const completedJob = {
  id: "job_pose_1",
  type: "pose_detect",
  status: "completed",
  result: {
    sources: [
      {
        sourceAssetId: "asset_lib_1",
        displayName: "Photo",
        sourcePath: "assets/images/p.png",
        sourceWidth: 768,
        sourceHeight: 1280,
        sourceAspect: 0.6,
        poses: [
          {
            personIndex: 0,
            facing: "front",
            bbox: [0.1, 0.1, 0.9, 0.9],
            meanConf: { body: 5.0, hands: 4.0, face: 4.5 },
            keypoints: [[0.5, 0.1, 5.0]],
            hands: [[], []],
            face: [],
            skeletonPreview: "/data/cache/pose_detect/job_pose_1/p_p0_skel.png",
          },
        ],
      },
    ],
  },
};

// The DWPose catalog entry as the API renders it (`type: "utility"`, one download row carrying
// both ONNX graphs). `installState` is what the Create tab's provisioning gate reads.
function dwposeModel(overrides = {}) {
  return {
    id: "dwpose_pose_detector",
    name: "DWPose Pose Detector",
    type: "utility",
    capabilities: [],
    installState: "installed",
    downloadSizeLabel: "330 MB",
    ...overrides,
  };
}

function makeContext(overrides = {}) {
  return {
    token: "test-token",
    activeProject: { id: "project_1", name: "Proj" },
    assets: [libAsset],
    characters: [],
    importAsset: vi.fn(),
    requestedGpu: "auto",
    jobs: [completedJob],
    models: [dwposeModel()],
    ...overrides,
  };
}

describe("PoseLibraryScreen — Create tab", () => {
  let container;
  let root;

  beforeEach(() => {
    global.IS_REACT_ACT_ENVIRONMENT = true;
    apiCalls.length = 0;
    poseAssets = [];
    appConfirmMock.mockClear();
    appConfirmMock.mockResolvedValue(true);
    ({ container, root } = mountRoot());
  });

  afterEach(async () => {
    await unmountRoot(root, container);
    vi.clearAllMocks();
  });

  async function render(context = makeContext()) {
    await act(async () => {
      root.render(
        <AppContext.Provider value={context}>
          <PoseLibraryScreen />
        </AppContext.Provider>,
      );
    });
    await act(async () => {}); // flush the refresh() effect
  }

  const byText = (text, selector = "button") =>
    [...document.body.querySelectorAll(selector)].find((el) => el.textContent.includes(text));

  // Drive photo → detect → review so the tests below start from a completed detection with
  // one editable candidate (mirrors the save-path test's setup).
  async function reachReview() {
    await render();
    await click(document.body.querySelector("#pose-library-tab-create"));
    await click(byText("Add images"));
    await click(byText("Asset Library"));
    await click(byText("Photo"));
    await click(exactBtn("Add 1"));
    await click(exactBtn("Done"));
    await click(byText("Generate poses"));
  }
  const exactBtn = (text) =>
    [...document.body.querySelectorAll("button")].find((el) => el.textContent.trim() === text);

  async function setInputValue(input, value) {
    await act(async () => {
      const setter = Object.getOwnPropertyDescriptor(window.HTMLInputElement.prototype, "value").set;
      setter.call(input, value);
      input.dispatchEvent(new window.Event("input", { bubbles: true }));
    });
  }

  it("opens the photo picker as Add photos, accepting images only (SW-7503)", async () => {
    await render();
    await click(document.body.querySelector("#pose-library-tab-create"));
    await click(byText("Add images"));
    const dialog = document.body.querySelector(".dataset-add-modal");
    expect(dialog.querySelector("#dataset-add-title").textContent).toBe("Add photos");
    expect(dialog.querySelector("input[type=file]").getAttribute("accept")).toBe("image/*");
  });

  it("runs photo → detect → categorize → save and posts to /api/v1/poses", async () => {
    await render();
    await click(document.body.querySelector("#pose-library-tab-create"));

    // Pick a Library image via the shared DatasetAddDialog.
    await click(byText("Add images"));
    await click(byText("Asset Library"));
    await click(byText("Photo")); // candidate card
    await click(exactBtn("Add 1")); // commit selection
    await click(exactBtn("Done")); // close dialog

    // A source chip + Generate button appear; fire the detector job.
    expect(container.textContent).toContain("Generate poses");
    await click(byText("Generate poses"));

    // The completed job (from context.jobs) yields one candidate to categorize.
    const categoryInput = document.body.querySelector('input[list="pose-category-suggestions"]');
    expect(categoryInput).toBeTruthy();
    await setInputValue(categoryInput, "standing");

    await click(byText("Save 1 pose"));

    const post = apiCalls.find((c) => c.method === "POST" && c.path === "/api/v1/poses");
    expect(post).toBeTruthy();
    const body = JSON.parse(post.body);
    expect(body.poses).toHaveLength(1);
    expect(body.poses[0]).toMatchObject({
      jobId: "job_pose_1",
      skeletonFile: "p_p0_skel.png",
      category: "standing",
      width: 768,
      height: 1280,
    });
    expect(body.poses[0].pose.keypoints).toEqual([[0.5, 0.1, 5.0]]);
    // After save, control returns to the Poses tab.
    expect(document.body.querySelector("#pose-library-panel-poses").hidden).toBe(false);
  });

  it("fires the detector with assetId sources, not browser paths", async () => {
    await render();
    await click(document.body.querySelector("#pose-library-tab-create"));
    await click(byText("Add images"));
    await click(byText("Asset Library"));
    await click(byText("Photo"));
    await click(exactBtn("Add 1"));
    await click(exactBtn("Done"));
    await click(byText("Generate poses"));

    const job = apiCalls.find((c) => c.method === "POST" && c.path === "/api/v1/jobs");
    expect(job).toBeTruthy();
    const body = JSON.parse(job.body);
    expect(body.type).toBe("pose_detect");
    expect(body.projectId).toBe("project_1");
    expect(body.payload.sources).toEqual([{ assetId: "asset_lib_1", displayName: "Photo" }]);
  });

  it("stages File-Upload sources as temporary uploads, not workspace assets", async () => {
    window.URL.createObjectURL = () => "blob:test";
    window.URL.revokeObjectURL = () => {};
    await render();
    await click(document.body.querySelector("#pose-library-tab-create"));
    await click(byText("Add images"));
    // File tab is the default; fire a change on its <input type=file> with an image.
    const fileInput = document.body.querySelector('input[type="file"]');
    const file = new File(["x"], "photo.png", { type: "image/png" });
    Object.defineProperty(fileInput, "files", { value: [file], configurable: true });
    await act(async () => {
      fileInput.dispatchEvent(new window.Event("change", { bubbles: true }));
    });

    // Staged via the transient endpoint — NEVER imported as a workspace asset.
    expect(apiCalls.some((c) => c.method === "POST" && c.path === "/api/v1/poses/sources")).toBe(true);
    expect(apiCalls.some((c) => c.method === "POST" && c.path.includes("/assets"))).toBe(false);

    // Generate forwards it as a temp path source (not an assetId).
    await click(byText("Generate poses"));
    const job = apiCalls.find((c) => c.method === "POST" && c.path === "/api/v1/jobs");
    expect(JSON.parse(job.body).payload.sources[0]).toMatchObject({
      path: "/data/cache/pose-uploads/upload-x.png",
      temp: true,
    });
  });

  it("flags a candidate that duplicates an existing saved pose and starts it unkept", async () => {
    const kps = Array.from({ length: 8 }, (_, i) => [0.5, 0.1 + 0.05 * i, 5.0]);
    // The reserved project already holds a pose with these keypoints…
    poseAssets = [poseAsset({ id: "asset_pose_existing", displayName: "Existing Pose", pose: { keypoints: kps } })];
    // …and the detector returns a candidate with the same keypoints (same photo).
    const source = completedJob.result.sources[0];
    const job = {
      ...completedJob,
      result: { sources: [{ ...source, poses: [{ ...source.poses[0], keypoints: kps }] }] },
    };
    await render(makeContext({ jobs: [job] }));
    await click(document.body.querySelector("#pose-library-tab-create"));
    await click(byText("Add images"));
    await click(byText("Asset Library"));
    await click(byText("Photo"));
    await click(exactBtn("Add 1"));
    await click(exactBtn("Done"));
    await click(byText("Generate poses"));

    expect(container.textContent).toContain("Possible duplicate of Existing Pose");
    // Duplicates start unkept → nothing queued to save.
    expect(byText("Save 0 pose")).toBeTruthy();
  });

  it("requires a workspace before creating poses", async () => {
    await render(makeContext({ activeProject: null }));
    await click(document.body.querySelector("#pose-library-tab-create"));
    expect(document.body.querySelector("#pose-library-panel-create").textContent).toContain("Open a workspace");
  });

  it("flags a completed detection as unsaved and prompts NO confirm to reach review (sc-11971)", async () => {
    await reachReview();
    // A completed detection with editable candidates surfaces the unsaved-work pill…
    expect(container.textContent).toContain("Review 1 candidate");
    expect(document.body.querySelector(".library-unsaved-badge")).toBeTruthy();
    // …and simply running detection + landing in review never prompts (only an explicit
    // discard does). Plain navigation is likewise non-destructive under keep-alive.
    expect(appConfirmMock).not.toHaveBeenCalled();
  });

  it("explicit 'Discard all' confirms via appConfirm and clears the review (sc-11971)", async () => {
    await reachReview();
    expect(document.body.querySelector('input[list="pose-category-suggestions"]')).toBeTruthy();

    appConfirmMock.mockResolvedValueOnce(true);
    await click(exactBtn("Discard all"));

    // Guarded through the desktop-safe dialog (danger tone), NOT window.confirm.
    expect(appConfirmMock).toHaveBeenCalledTimes(1);
    expect(appConfirmMock.mock.calls[0][0]).toMatchObject({ tone: "danger" });
    // Review is gone: candidates cleared and phase back to idle (no category input, no
    // review toolbar, no unsaved pill).
    expect(document.body.querySelector('input[list="pose-category-suggestions"]')).toBeNull();
    expect(container.textContent).not.toContain("Review 1 candidate");
    expect(document.body.querySelector(".library-unsaved-badge")).toBeNull();
  });

  it("keeps the review when 'Discard all' is cancelled (sc-11971)", async () => {
    await reachReview();
    appConfirmMock.mockResolvedValueOnce(false);
    await click(exactBtn("Discard all"));

    expect(appConfirmMock).toHaveBeenCalledTimes(1);
    // Cancelled → the detected poses + edits stay put.
    expect(container.textContent).toContain("Review 1 candidate");
    expect(document.body.querySelector('input[list="pose-category-suggestions"]')).toBeTruthy();
  });

  // DWPose provisioning gate. The worker's resolver is cache-only since sc-17634, so without this
  // the only way to discover a missing detector was to fire a pose_detect job and read its failure
  // — from a screen that offered no way to install it.
  describe("DWPose provisioning gate", () => {
    it("replaces the create flow with a download offer when the detector is missing", async () => {
      await render(makeContext({ models: [dwposeModel({ installState: "missing" })] }));
      await click(document.body.querySelector("#pose-library-tab-create"));

      const panel = document.body.querySelector("#pose-library-panel-create");
      expect(panel.querySelector(".model-availability-gate")).toBeTruthy();
      expect(panel.textContent).toContain("needs the DWPose detector");
      expect(panel.textContent).toContain("DWPose Pose Detector");
      expect(panel.textContent).toContain("330 MB");
      // The create flow itself is unmounted — no way to stage photos for a job that cannot run.
      expect(byText("Add images")).toBeFalsy();
      expect(panel.textContent).not.toContain("Generate poses");
    });

    it("enqueues the detector download from the gate", async () => {
      const createModelDownloadJob = vi.fn(async () => ({ id: "job_dl_1", status: "queued" }));
      await render(
        makeContext({ models: [dwposeModel({ installState: "missing" })], createModelDownloadJob }),
      );
      await click(document.body.querySelector("#pose-library-tab-create"));
      await click(exactBtn("Download"));

      expect(createModelDownloadJob).toHaveBeenCalledTimes(1);
      expect(createModelDownloadJob.mock.calls[0][0]).toMatchObject({ id: "dwpose_pose_detector" });
    });

    it("shows progress for an in-flight detector download instead of a second Download", async () => {
      await render(
        makeContext({
          models: [dwposeModel({ installState: "missing" })],
          jobs: [
            completedJob,
            {
              id: "job_dl_1",
              type: "model_download",
              status: "downloading",
              progress: 0.42,
              payload: { modelId: "dwpose_pose_detector" },
            },
          ],
        }),
      );
      await click(document.body.querySelector("#pose-library-tab-create"));

      expect(exactBtn("Download")).toBeFalsy();
      expect(exactBtn("downloading")).toBeTruthy();
    });

    // A torn install fails to load exactly like a missing one, so it gates too.
    it("gates an incomplete install", async () => {
      await render(makeContext({ models: [dwposeModel({ installState: "incomplete" })] }));
      await click(document.body.querySelector("#pose-library-tab-create"));

      expect(document.body.querySelector(".model-availability-gate")).toBeTruthy();
    });

    it("renders the create flow when the detector is installed", async () => {
      await render();
      await click(document.body.querySelector("#pose-library-tab-create"));

      expect(document.body.querySelector(".model-availability-gate")).toBeNull();
      expect(byText("Add images")).toBeTruthy();
    });

    // Absent entry ⇒ ready: `models` is [] before the catalog lands (and on an API too old to
    // declare the entry), and gating on "not found" would flash the gate over — or permanently
    // hide — a working install.
    it("stays available when the catalog doesn't declare the detector", async () => {
      await render(makeContext({ models: [] }));
      await click(document.body.querySelector("#pose-library-tab-create"));

      expect(document.body.querySelector(".model-availability-gate")).toBeNull();
      expect(byText("Add images")).toBeTruthy();
    });
  });
});
