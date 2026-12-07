import { deferred } from "../testUtils/async.js";
import React, { act } from "react";
import { createRoot } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

const { apiFetchMock } = vi.hoisted(() => ({ apiFetchMock: vi.fn() }));
vi.mock("../api.js", async (importOriginal) => ({
  ...(await importOriginal()),
  apiFetch: apiFetchMock,
}));

import { useTraining } from "./useTraining.js";



describe("useTraining deleteTrainingDataset", () => {
  let container;
  let root;
  let latest;
  let projectRef;
  let setError;
  let setJobs;

  function Harness({ project }) {
    latest = useTraining({
      token: "token",
      activeProject: project,
      activeProjectRef: projectRef,
      setError,
      setJobs,
    });
    return null;
  }

  beforeEach(async () => {
    global.IS_REACT_ACT_ENVIRONMENT = true;
    apiFetchMock.mockReset();
    setError = vi.fn();
    setJobs = vi.fn();
    projectRef = { current: { id: "project_a" } };
    container = document.createElement("div");
    document.body.appendChild(container);
    root = createRoot(container);
    await act(async () => {
      root.render(<Harness project={{ id: "project_a" }} />);
    });
  });

  afterEach(async () => {
    await act(async () => root.unmount());
    container.remove();
  });

  it("moves a dataset with its observed revision and refreshes the source workspace", async () => {
    apiFetchMock.mockResolvedValueOnce({ id: "a/b", projectId: "project_b" }).mockResolvedValueOnce([]);
    await act(async () => latest.moveTrainingDataset("a/b", "project_b", 7));
    expect(apiFetchMock).toHaveBeenNthCalledWith(1, "/api/v1/projects/project_a/training/datasets/a%2Fb/move", "token", {
      method: "POST", body: JSON.stringify({ destinationProjectId: "project_b", expectedVersion: 7 }),
    });
    expect(apiFetchMock).toHaveBeenNthCalledWith(2, "/api/v1/projects/project_a/training/datasets", "token", expect.any(Object));
  });

  it("issues a DELETE for the dataset, then refreshes the list", async () => {
    // Seed a two-dataset list so a successful refresh visibly replaces state.
    await act(async () => {
      latest.setTrainingDatasets([{ id: "ds_1" }, { id: "ds_2" }]);
    });

    const deleted = { id: "ds_1", status: "deleted" };
    apiFetchMock.mockResolvedValueOnce(deleted); // DELETE
    apiFetchMock.mockResolvedValueOnce([{ id: "ds_2" }]); // refresh GET

    let result;
    await act(async () => {
      result = await latest.deleteTrainingDataset("ds_1");
    });

    expect(result).toEqual(deleted);
    expect(apiFetchMock).toHaveBeenCalledTimes(2);
    expect(apiFetchMock.mock.calls[0]).toEqual([
      "/api/v1/projects/project_a/training/datasets/ds_1",
      "token",
      { method: "DELETE" },
    ]);
    // The follow-up refresh hits the list endpoint and replaces the cached datasets.
    expect(apiFetchMock.mock.calls[1][0]).toBe("/api/v1/projects/project_a/training/datasets");
    expect(latest.trainingDatasets).toEqual([{ id: "ds_2" }]);
  });

  it("uploads a prepared bundle to the encoded dataset item endpoint and refreshes", async () => {
    const updated = { id: "ds/a", items: [{ id: "item/b", ltxPreparedBundlePath: "prepared/item_b.safetensors" }] };
    apiFetchMock.mockResolvedValueOnce(updated);
    apiFetchMock.mockResolvedValueOnce([]);
    const file = new File(["bundle"], "prepared.safetensors", { type: "application/octet-stream" });

    let result;
    await act(async () => {
      result = await latest.uploadLtxPreparedBundle("ds/a", "item/b", file);
    });

    expect(result).toEqual(updated);
    expect(apiFetchMock.mock.calls[0][0]).toBe(
      "/api/v1/projects/project_a/training/datasets/ds%2Fa/items/item%2Fb/ltx-prepared-bundle",
    );
    expect(apiFetchMock.mock.calls[0][2].method).toBe("POST");
    expect(apiFetchMock.mock.calls[0][2].body).toBeInstanceOf(FormData);
    expect(apiFetchMock.mock.calls[1][0]).toBe("/api/v1/projects/project_a/training/datasets");
  });

  it("removes a prepared bundle with a DELETE to the encoded item endpoint and refreshes (SW-7468)", async () => {
    const updated = { id: "ds/a", items: [{ id: "item/b" }] };
    apiFetchMock.mockResolvedValueOnce(updated);
    apiFetchMock.mockResolvedValueOnce([]);

    let result;
    await act(async () => {
      result = await latest.removeLtxPreparedBundle("ds/a", "item/b");
    });

    expect(result).toEqual(updated);
    expect(apiFetchMock.mock.calls[0]).toEqual([
      "/api/v1/projects/project_a/training/datasets/ds%2Fa/items/item%2Fb/ltx-prepared-bundle",
      "token",
      { method: "DELETE" },
    ]);
    expect(apiFetchMock.mock.calls[1][0]).toBe("/api/v1/projects/project_a/training/datasets");
  });

  it("removes a subject mask with a DELETE and answers with the report (SW-7468)", async () => {
    const report = { datasetId: "ds/a", total: 1, masked: 0, items: [{ itemId: "item/b", hasMask: false }] };
    apiFetchMock.mockResolvedValueOnce(report);

    let result;
    await act(async () => {
      result = await latest.removeTrainingDatasetSubjectMask("ds/a", "item/b");
    });

    expect(result).toEqual(report);
    expect(apiFetchMock.mock.calls).toEqual([[
      "/api/v1/projects/project_a/training/datasets/ds%2Fa/items/item%2Fb/subject-mask",
      "token",
      { method: "DELETE" },
    ]]);
    await expect(latest.removeTrainingDatasetSubjectMask("ds/a")).rejects.toThrow("Save the dataset before removing a subject mask.");
  });

  it("encodes the dataset id in the request path", async () => {
    apiFetchMock.mockResolvedValueOnce({ id: "a/b", status: "deleted" });
    apiFetchMock.mockResolvedValueOnce([]);

    await act(async () => {
      await latest.deleteTrainingDataset("a/b");
    });

    expect(apiFetchMock.mock.calls[0][0]).toBe("/api/v1/projects/project_a/training/datasets/a%2Fb");
  });

  it("throws without calling the API when no dataset id is given", async () => {
    await expect(latest.deleteTrainingDataset()).rejects.toThrow("Select a training dataset first.");
    expect(apiFetchMock).not.toHaveBeenCalled();
  });

  it("skips the refresh when the originating project is no longer active", async () => {
    const request = deferred();
    apiFetchMock.mockReturnValueOnce(request.promise); // DELETE stays pending

    const pending = latest.deleteTrainingDataset("ds_1");

    // Switch the active project before the DELETE resolves — the stale refresh must not fire.
    projectRef.current = { id: "project_b" };
    await act(async () => {
      root.render(<Harness project={{ id: "project_b" }} />);
    });

    let result;
    await act(async () => {
      request.resolve({ id: "ds_1", status: "deleted" });
      result = await pending;
    });

    expect(result).toEqual({ id: "ds_1", status: "deleted" });
    // Only the DELETE ran; no follow-up list refresh for the abandoned project.
    expect(apiFetchMock).toHaveBeenCalledTimes(1);
  });
});
