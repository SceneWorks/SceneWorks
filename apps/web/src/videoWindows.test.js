import { describe, expect, it } from "vitest";
import { editVideoWindow, planVideoWindows, videoWindowAt, videoWindowsRunSettings } from "./videoWindows.js";

describe("continuous H3 planning", () => {
  it("uses native window spacing and exact frame and sample clocks", () => {
    const { plan, error } = planVideoWindows({ totalFrames: 482, windowFrames: 192, overlapFrames: 39 }, { steps: 4 });
    expect(error).toBeNull();
    expect(plan).toMatchObject({ count: 3, stride: 153, handoffStep: 2, audioSampleCount: 642667 });
    expect([0, 1, 2].map((index) => videoWindowAt(plan, index))).toEqual([
      { start: 0, physicalFrames: 192, outputStart: 0, outputEnd: 172 },
      { start: 153, physicalFrames: 192, outputStart: 172, outputEnd: 325 },
      { start: 306, physicalFrames: 192, outputStart: 325, outputEnd: 482 },
    ]);
  });

  it("uses the native minimum for a short physical window and keeps the logical output exact", () => {
    const { plan } = planVideoWindows({ totalFrames: 1 }, { steps: 4 });
    expect(plan).toMatchObject({ count: 1, audioSampleCount: 1333 });
    expect(videoWindowAt(plan, 0)).toEqual({ start: 0, physicalFrames: 124, outputStart: 0, outputEnd: 1 });
  });

  it("uses sparse overrides and preserves full unsigned seed precision", () => {
    const settings = editVideoWindow({ totalFrames: 482 }, 2, { prompt: "A turn to the left", seed: "18446744073709551615" });
    expect(planVideoWindows(settings, { steps: 4 }).error).toBeNull();
    expect(planVideoWindows(editVideoWindow(settings, 2, { seed: "18446744073709551616" }), { steps: 4 }).error)
      .toContain("Window 3");
    expect(planVideoWindows({ ...settings, totalFrames: 124 }, { steps: 4 }).error).toContain("outside the current timeline");
    expect(videoWindowsRunSettings(videoWindowsRunSettings(settings, { window: 2 })))
      .toEqual(settings);
    expect(settings.windows[0].seed).toBe("18446744073709551615");
  });
});
