import React, { act } from "react";
import { createRoot } from "react-dom/client";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { catalogsApi } from "../api/catalogsResources.js";
import { deferred } from "../testUtils/async.js";
import { CatalogVideoDataset } from "./CatalogVideoDataset.jsx";
import { CatalogVideoCaption } from "./CatalogVideoCaption.jsx";

vi.mock("../api/catalogsResources.js", () => ({
  catalogsApi: { videoDatasetPreview: vi.fn(), videoDatasetBuild: vi.fn(), videoCaption: vi.fn() },
}));

let container;
let root;

beforeEach(() => {
  globalThis.IS_REACT_ACT_ENVIRONMENT = true;
  container = document.createElement("div");
  document.body.append(container);
  root = createRoot(container);
});
afterEach(() => {
  act(() => root.unmount());
  container.remove();
  localStorage.clear();
  vi.clearAllMocks();
  delete globalThis.IS_REACT_ACT_ENVIRONMENT;
});

function button(label) {
  return Array.from(container.querySelectorAll("button")).find((entry) => entry.textContent.trim() === label);
}
async function click(label) {
  await act(async () => button(label).click());
}

it("confirms the exact video profile and preview before publication", async () => {
  const spy = vi.mocked(catalogsApi.videoDatasetPreview);
  spy.mockImplementation(async (_catalog, _token, { body }) => ({
    fingerprint: "checked-preview",
    profile: JSON.parse(body),
    rows: [
      { recordId: "ready", relativePath: "ready.mp4", omission: null, caption: "", hasAudio: true },
      { recordId: "short", relativePath: "short.mp4", omission: "too_short", caption: "", hasAudio: null },
    ],
  }));
  vi.mocked(catalogsApi.videoDatasetBuild).mockResolvedValue({ dataset: { name: "Scenes", id: "ds1", projectId: "p1" } });

  await act(async () => root.render(<CatalogVideoDataset catalogId="cat1" token="token" projects={[{ id: "p1", name: "Film" }]} />));
  await click("Preview kept clips");
  expect(container.textContent).toContain("Too short for this profile");
  expect(container.textContent).toContain("1 without captions");
  expect(container.textContent).toContain("49 frames · 24 FPS · 512 × 512");
  expect(catalogsApi.videoDatasetBuild).not.toHaveBeenCalled();

  const build = container.querySelector("form:has([name='project'])");
  build.elements.project.value = "p1";
  build.elements.name.value = "Scenes";
  build.elements.omissions.checked = true;
  build.elements.uncaptioned.checked = true;
  await click("Create video training dataset");
  const request = JSON.parse(catalogsApi.videoDatasetBuild.mock.calls[0][2].body);
  expect(request).toMatchObject({
    projectId: "p1", name: "Scenes", fingerprint: "checked-preview",
    profile: JSON.parse(spy.mock.calls[0][2].body),
    acknowledgeOmissions: true, acknowledgeUncaptioned: true,
  });
  expect(request.idempotencyKey).toBeTruthy();
  expect(container.querySelector("a[download]").getAttribute("href")).toContain("/p1/training/datasets/ds1/video-export");
});

it("shows a generated suggestion without overwriting the displayed manual caption", async () => {
  const caption = vi.mocked(catalogsApi.videoCaption);
  let generated = null;
  caption.mockImplementation(async (_catalog, _record, _token, { method } = {}) => {
    if (method === "POST") {
      generated = "The camera moves to the right.";
      return { id: "job1", status: "queued" };
    }
    return { manual: "Original manual caption.", generated };
  });
  const record = { id: "record1", metadata: { acquisition: { contentHash: "checked" }, videoShot: { startFrame: 0, endFrame: 12 } } };
  await act(async () => root.render(<CatalogVideoCaption catalogId="cat1" record={record} token="token" />));
  await click("Generate motion description");
  expect(JSON.parse(caption.mock.calls.find((call) => call[3].method === "POST")[3].body)).toEqual({ expectedContentHash: "checked" });
  expect(container.querySelector("textarea").value).toBe("Original manual caption.");
  expect(container.textContent).toContain("The camera moves to the right.");
});

it("keeps the saved caption and polls the latest job after an older GET completes", async () => {
  vi.useFakeTimers();
  try {
    const stale = deferred();
    const newest = deferred();
    let count = 0;
    let preSaveSignal;
    vi.mocked(catalogsApi.videoCaption).mockImplementation(async (_catalog, _record, _token, options) => {
      if (options.method === "PUT") return { manual: "My saved caption", jobStatus: "running" };
      count += 1;
      if (count === 1) return { manual: "Previous caption", jobStatus: "running" };
      if (count === 2) {
        preSaveSignal = options.signal;
        return stale.promise;
      }
      return newest.promise;
    });
    const record = { id: "record1", metadata: { acquisition: { contentHash: "checked" }, videoShot: { startFrame: 0, endFrame: 12 } } };
    await act(async () => root.render(<CatalogVideoCaption catalogId="cat1" record={record} token="token" />));
    await act(async () => vi.advanceTimersByTimeAsync(1300));
    expect(count).toBe(2);
    const input = container.querySelector("textarea");
    await act(async () => {
      Object.getOwnPropertyDescriptor(window.HTMLTextAreaElement.prototype, "value").set.call(input, "My saved caption");
      input.dispatchEvent(new Event("input", { bubbles: true }));
    });
    await click("Save caption");
    expect(input.value).toBe("My saved caption");
    expect(preSaveSignal.aborted).toBe(true);
    expect(count).toBe(3);
    await act(async () => stale.resolve({ manual: "Previous caption", generated: "Old job", jobStatus: "completed" }));
    expect(input.value).toBe("My saved caption");
    expect(container.textContent).toContain("Motion description queued");
    await act(async () => newest.resolve({ manual: "My saved caption", generated: "Latest job", jobStatus: "completed" }));
    expect(input.value).toBe("My saved caption");
    expect(container.textContent).not.toContain("Old job");
    expect(container.textContent).toContain("Latest job");
  } finally {
    vi.useRealTimers();
  }
});

it("retains the current shot caption after a previous shot's read resolves", async () => {
  const previous = deferred();
  const record = (hash) => ({
    id: "same-start-frame",
    metadata: { acquisition: { contentHash: hash }, videoShot: { startFrame: 0, endFrame: 12 } },
  });
  vi.mocked(catalogsApi.videoCaption).mockReturnValueOnce(previous.promise)
    .mockResolvedValueOnce({ manual: "Current shot" });
  await act(async () => root.render(<CatalogVideoCaption catalogId="cat1" record={record("old-range")} token="token" />));
  await act(async () => root.render(<CatalogVideoCaption catalogId="cat1" record={record("new-range")} token="token" />));
  await act(async () => previous.resolve({ manual: "Previous shot" }));
  expect(container.querySelector("textarea").value).toBe("Current shot");
});
