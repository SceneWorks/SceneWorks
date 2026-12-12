// SW-6058 / SW-6061 — the RefMod job creators send the request the panel built: the library scope
// ("This project only") reaches the API on the route of the project it names.

import React, { act } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { mountRoot, unmountRoot } from "../testUtils/dom.js";

const calls = vi.hoisted(() => []);
vi.mock("../api.js", async (importOriginal) => {
  const actual = await importOriginal();
  return {
    ...actual,
    apiFetch: vi.fn(async (path, _token, options = {}) => {
      calls.push({ path, options });
      return { id: "job_1", type: "ref_mod_create", payload: {} };
    }),
  };
});

import { useJobCreators } from "./useJobCreators.js";

describe("RefMod job creators", () => {
  let container;
  let root;
  let creators;

  beforeEach(() => {
    global.IS_REACT_ACT_ENVIRONMENT = true;
    calls.length = 0;
    ({ container, root } = mountRoot());
  });

  afterEach(async () => {
    await unmountRoot(root, container);
  });

  function Probe() {
    creators = useJobCreators({
      token: "test-token",
      activeProject: { id: "project 1" },
      requestedGpu: "auto",
      setJobs: vi.fn(),
      setError: vi.fn(),
      setActiveView: vi.fn(),
      activeViewRef: { current: "Train" },
      confirmWorkflowEmbeddingBeforeGeneration: vi.fn(),
    });
    return null;
  }

  async function render() {
    await act(async () => root.render(<Probe />));
  }

  it("sends the library scope of a single RefMod on the project's route", async () => {
    await render();
    const recipe = { name: "Ada" };
    await act(async () => {
      await creators.context.createRefModJob({
        inputs: [{ kind: "asset", assetId: "img_a" }],
        load: { maxItems: 32 },
        recipe,
        scope: "project",
      });
    });
    expect(calls).toHaveLength(1);
    expect(calls[0].path).toBe("/api/v1/projects/project%201/ref-mods/jobs");
    expect(JSON.parse(calls[0].options.body)).toEqual({
      inputs: [{ kind: "asset", assetId: "img_a" }],
      load: { maxItems: 32 },
      recipe,
      requestedGpu: "auto",
      scope: "project",
    });
    // The global library (the default) sends no scope.
    await act(async () => {
      await creators.context.createRefModJob({ inputs: [], load: {}, recipe });
    });
    expect(JSON.parse(calls[1].options.body).scope).toBeUndefined();
  });

  it("sends a batch with its scope and requested GPU on the project's route", async () => {
    await render();
    await act(async () => {
      await creators.context.createRefModBatchJob({
        items: [{ datasetId: "ds_a" }],
        load: {},
        recipe: { name: "" },
        scope: "project",
      });
    });
    expect(calls[0].path).toBe("/api/v1/projects/project%201/ref-mods/batch/jobs");
    expect(JSON.parse(calls[0].options.body)).toMatchObject({ scope: "project", requestedGpu: "auto" });
  });
});
