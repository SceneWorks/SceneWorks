import { act } from "react";
import { createRoot } from "react-dom/client";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { CatalogVideoShotEditor } from "./CatalogVideoShotEditor.jsx";

const { videoUrl } = vi.hoisted(() => ({ videoUrl: vi.fn() }));
vi.mock("../api/catalogsMedia.js", () => ({ catalogVideoUrl: videoUrl }));

let container;
let root;

beforeEach(() => {
  globalThis.IS_REACT_ACT_ENVIRONMENT = true;
  container = document.createElement("div");
  root = createRoot(container);
});

afterEach(async () => {
  await act(async () => root.unmount());
  delete globalThis.IS_REACT_ACT_ENVIRONMENT;
  videoUrl.mockReset();
});

it("resumes the current playhead when the same video gets a fresh media ticket", async () => {
  const record = {
    id: "shot-1",
    metadata: { videoShot: { startFrame: 3, endFrame: 10, frameCount: 20, startUs: 375000, endUs: 1250000 } },
  };
  const onEdit = vi.fn();
  const shot = () => (
    <CatalogVideoShotEditor catalogId="cat-1" record={record} disabled={false} onEdit={onEdit} />
  );

  videoUrl.mockReturnValue("/source?ticket=original");
  await act(async () => root.render(shot()));
  const video = container.querySelector("video");
  await act(async () => video.dispatchEvent(new Event("loadedmetadata")));
  expect(video.currentTime).toBe(0.375);
  await act(async () => {
    video.currentTime = 0.875;
    video.dispatchEvent(new Event("timeupdate"));
  });

  videoUrl.mockReturnValue("/source?ticket=refreshed");
  await act(async () => root.render(shot()));
  expect(video.getAttribute("src")).toMatch(/ticket=refreshed$/);
  // Native media elements may reset their clock before loading new metadata.
  await act(async () => {
    video.currentTime = 0;
    video.dispatchEvent(new Event("timeupdate"));
  });
  await act(async () => video.dispatchEvent(new Event("loadedmetadata")));
  expect(video.currentTime).toBe(0.875);

  const split = [...container.querySelectorAll("button")].find((item) => item.textContent === "Split at playhead");
  await act(async () => split.click());
  expect(onEdit).toHaveBeenCalledWith({ operation: "split", atUs: 875000 });
});
