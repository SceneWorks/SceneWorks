import React, { act } from "react";
import { createRoot } from "react-dom/client";
import { afterEach, describe, it, expect, vi } from "vitest";
import {
  UPSCALE_ENGINES,
  upscaleFactorsForEngine,
  upscaleEngineHasSoftness,
  upscaleEngineHasCreativity,
  availableUpscaleEngines,
  useUpscaleEngineFallback,
  DEFAULT_UPSCALE_ENGINE,
  isOfferedUpscaleEngine,
} from "./upscaleEngines.js";

// sc-8853: the upscale table + gating hook are now single-sourced. These lock in
// the canonical `key` shape and the stale-selection fallback both studios share.

// Minimal hook harness (this project has no @testing-library/react — existing
// tests drive react-dom/client directly, mirrored here).
let container = null;
let root = null;
afterEach(() => {
  if (root) act(() => root.unmount());
  root = null;
  container = null;
});
function renderHook(props) {
  container = document.createElement("div");
  function Harness() {
    useUpscaleEngineFallback(props);
    return null;
  }
  act(() => {
    root = createRoot(container);
    root.render(<Harness />);
  });
}

describe("UPSCALE_ENGINES table (canonical key shape)", () => {
  it("keys every engine on `key` (not the old ImageStudio `id`)", () => {
    for (const engine of UPSCALE_ENGINES) {
      expect(engine.key).toBeTruthy();
      expect(engine.id).toBeUndefined();
      expect(engine.label).toBeTruthy();
      expect(Array.isArray(engine.factors)).toBe(true);
    }
  });

  it("exposes the known engines (Iris joined in sc-25683, Kandinsky ImageSR 2.0 in SW-7281; AuraSR retired in SW-7541)", () => {
    expect(UPSCALE_ENGINES.map((e) => e.key)).toEqual(["real-esrgan", "seedvr2", "kandinsky-imagesr", "iris"]);
    expect(UPSCALE_ENGINES.find((e) => e.key === "iris").restoration).toBe(true);
    expect(UPSCALE_ENGINES.find((e) => e.key === "kandinsky-imagesr").creativity).toBe(true);
  });

  it("resolves factors per engine key, defaulting to [2,4]", () => {
    expect(upscaleFactorsForEngine("real-esrgan")).toEqual([2, 4]);
    expect(upscaleFactorsForEngine("kandinsky-imagesr")).toEqual([2, 4]);
    // The retired engine has no table entry any more, so it resolves like any unknown key.
    expect(upscaleFactorsForEngine("aura-sr")).toEqual([2, 4]);
    expect(upscaleFactorsForEngine("nonexistent")).toEqual([2, 4]);
  });

  it("reports softness only for seedvr2 and creativity only for kandinsky-imagesr", () => {
    expect(upscaleEngineHasSoftness("seedvr2")).toBe(true);
    expect(upscaleEngineHasSoftness("real-esrgan")).toBe(false);
    expect(upscaleEngineHasSoftness("kandinsky-imagesr")).toBe(false);
    expect(upscaleEngineHasSoftness("aura-sr")).toBe(false);
    expect(upscaleEngineHasCreativity("kandinsky-imagesr")).toBe(true);
    expect(upscaleEngineHasCreativity("seedvr2")).toBe(false);
    expect(upscaleEngineHasCreativity("real-esrgan")).toBe(false);
    expect(upscaleEngineHasCreativity("iris")).toBe(false);
  });
});

describe("availableUpscaleEngines", () => {
  it("drops seedvr2 when its capability is absent", () => {
    const caps = { features: {} };
    expect(availableUpscaleEngines(caps).map((e) => e.key)).toEqual(["real-esrgan"]);
  });

  it("keeps seedvr2 when the platform supports it", () => {
    const caps = { features: { imageUpscaleSeedvr2: { supported: true } } };
    expect(availableUpscaleEngines(caps).map((e) => e.key)).toEqual(["real-esrgan", "seedvr2"]);
  });

  it("offers Iris only where a lane exists AND its own task entry is installed (sc-25683)", () => {
    const caps = { features: { imageUpscaleSeedvr2: { supported: true }, imageUpscaleIris: { supported: true } } };
    const installed = [{ id: "iris_3b_restore", installState: "installed" }];
    expect(availableUpscaleEngines(caps, installed).map((e) => e.key)).toEqual(["real-esrgan", "seedvr2", "iris"]);
    // Not installed / generation-only / unknown catalog → not offered.
    expect(availableUpscaleEngines(caps, [{ id: "iris_3b_restore", installState: "missing" }]).map((e) => e.key)).not.toContain("iris");
    expect(availableUpscaleEngines(caps, [{ id: "iris_3b", installState: "installed" }]).map((e) => e.key)).not.toContain("iris");
    expect(availableUpscaleEngines(caps).map((e) => e.key)).not.toContain("iris");
    // No lane on this platform → not offered even when installed.
    expect(availableUpscaleEngines({ features: {} }, installed).map((e) => e.key)).not.toContain("iris");
  });

  // Round 2 (5): an installed trained restoration model runs without the release export.
  it("offers Iris with only a trained restoration model installed", () => {
    const caps = { features: { imageUpscaleIris: { supported: true } } };
    const trained = { id: "my_restore", installState: "installed", trainedCheckpoint: { task: "restoration" } };
    const models = [{ id: "iris_3b_restore", installState: "missing" }, trained];
    expect(availableUpscaleEngines(caps, models).map((e) => e.key)).toContain("iris");
    // A trained model of another task, or one not installed, does not count.
    expect(
      availableUpscaleEngines(caps, [{ ...trained, trainedCheckpoint: { task: "depth" } }]).map((e) => e.key),
    ).not.toContain("iris");
    expect(availableUpscaleEngines(caps, [{ ...trained, installState: "missing" }]).map((e) => e.key)).not.toContain("iris");
  });

  it("offers Kandinsky ImageSR 2.0 only where a lane exists AND kandinsky_imagesr_2 is installed (SW-7281)", () => {
    const caps = { features: { imageUpscaleKandinskyImagesr: { supported: true } } };
    const installed = [{ id: "kandinsky_imagesr_2", installState: "installed" }];
    expect(availableUpscaleEngines(caps, installed).map((e) => e.key)).toEqual(["real-esrgan", "kandinsky-imagesr"]);
    expect(availableUpscaleEngines(caps, [{ id: "kandinsky_imagesr_2", installState: "missing" }]).map((e) => e.key)).not.toContain("kandinsky-imagesr");
    expect(availableUpscaleEngines(caps, [{ id: "kandinsky_imagesr_2", installState: "incomplete" }]).map((e) => e.key)).not.toContain("kandinsky-imagesr");
    expect(availableUpscaleEngines(caps).map((e) => e.key)).not.toContain("kandinsky-imagesr");
    expect(availableUpscaleEngines({ features: {} }, installed).map((e) => e.key)).not.toContain("kandinsky-imagesr");
  });
});

describe("useUpscaleEngineFallback", () => {
  it("snaps a gated-out engine back to the default and clamps the factor", () => {
    const setUpscaleEngine = vi.fn();
    const setUpscaleFactor = vi.fn();
    renderHook({
        macCapabilities: { features: {} }, // seedvr2 gated out
        upscaleEngine: "seedvr2",
        setUpscaleEngine,
        upscaleFactor: 4,
        setUpscaleFactor,
      });
    expect(setUpscaleEngine).toHaveBeenCalledWith(DEFAULT_UPSCALE_ENGINE);
    // factor 4 IS valid for real-esrgan, so it is not re-clamped.
    expect(setUpscaleFactor).not.toHaveBeenCalled();
  });

  it("clamps the factor when the current one is invalid for the default engine", () => {
    const setUpscaleEngine = vi.fn();
    const setUpscaleFactor = vi.fn();
    renderHook({
        macCapabilities: { features: {} },
        upscaleEngine: "seedvr2",
        setUpscaleEngine,
        upscaleFactor: 3, // not in real-esrgan factors [2,4]
        setUpscaleFactor,
      });
    expect(setUpscaleEngine).toHaveBeenCalledWith(DEFAULT_UPSCALE_ENGINE);
    expect(setUpscaleFactor).toHaveBeenCalledWith(2);
  });

  // SW-7541: a saved or replayed selection of the retired AuraSR engine keeps its recorded identity
  // — the studio names it and blocks Generate — rather than silently running on Real-ESRGAN.
  it("leaves a retired engine selection alone instead of swapping it", () => {
    const setUpscaleEngine = vi.fn();
    const setUpscaleFactor = vi.fn();
    renderHook({
        macCapabilities: { features: {} },
        upscaleEngine: "aura-sr",
        setUpscaleEngine,
        upscaleFactor: 4,
        setUpscaleFactor,
      });
    expect(setUpscaleEngine).not.toHaveBeenCalled();
    expect(setUpscaleFactor).not.toHaveBeenCalled();
    expect(isOfferedUpscaleEngine("aura-sr")).toBe(false);
    expect(isOfferedUpscaleEngine("real-esrgan")).toBe(true);
    // Spellings the worker still canonicalizes to Real-ESRGAN are the shipped engine, not retired.
    expect(isOfferedUpscaleEngine("real_esrgan")).toBe(true);
    expect(isOfferedUpscaleEngine("realesrgan")).toBe(true);
    expect(upscaleFactorsForEngine("real_esrgan")).toEqual([2, 4]);
  });

  it("snaps a restored Iris selection back only once the catalog shows it uninstalled", () => {
    const caps = { features: { imageUpscaleIris: { supported: true } } };
    const setUpscaleEngine = vi.fn();
    const setUpscaleFactor = vi.fn();
    // Catalog not loaded yet → keep the restored selection.
    renderHook({ macCapabilities: caps, models: [], upscaleEngine: "iris", setUpscaleEngine, upscaleFactor: 4, setUpscaleFactor });
    expect(setUpscaleEngine).not.toHaveBeenCalled();
    act(() => root.unmount());
    root = null;
    renderHook({
      macCapabilities: caps,
      models: [{ id: "iris_3b_restore", installState: "missing" }],
      upscaleEngine: "iris",
      setUpscaleEngine,
      upscaleFactor: 4,
      setUpscaleFactor,
    });
    expect(setUpscaleEngine).toHaveBeenCalledWith(DEFAULT_UPSCALE_ENGINE);
  });

  it("snaps a restored Kandinsky selection back only once the catalog shows it uninstalled", () => {
    const caps = { features: { imageUpscaleKandinskyImagesr: { supported: true } } };
    const setUpscaleEngine = vi.fn();
    const setUpscaleFactor = vi.fn();
    renderHook({ macCapabilities: caps, models: [], upscaleEngine: "kandinsky-imagesr", setUpscaleEngine, upscaleFactor: 2, setUpscaleFactor });
    expect(setUpscaleEngine).not.toHaveBeenCalled();
    act(() => root.unmount());
    root = null;
    renderHook({
      macCapabilities: caps,
      models: [{ id: "kandinsky_imagesr_2", installState: "missing" }],
      upscaleEngine: "kandinsky-imagesr",
      setUpscaleEngine,
      upscaleFactor: 2,
      setUpscaleFactor,
    });
    expect(setUpscaleEngine).toHaveBeenCalledWith(DEFAULT_UPSCALE_ENGINE);
  });

  it("does nothing when the selected engine is allowed", () => {
    const setUpscaleEngine = vi.fn();
    const setUpscaleFactor = vi.fn();
    renderHook({
        macCapabilities: { features: { imageUpscaleSeedvr2: { supported: true } } },
        upscaleEngine: "seedvr2",
        setUpscaleEngine,
        upscaleFactor: 2,
        setUpscaleFactor,
      });
    expect(setUpscaleEngine).not.toHaveBeenCalled();
    expect(setUpscaleFactor).not.toHaveBeenCalled();
  });
});
