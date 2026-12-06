import React, { act } from "react";
import { createRoot } from "react-dom/client";
import { describe, expect, it, vi } from "vitest";

const { apiFetchMock } = vi.hoisted(() => ({ apiFetchMock: vi.fn() }));
vi.mock("../api.js", () => ({ apiFetch: apiFetchMock, isAbortError: () => false }));
import { useModelsAndLoras } from "./useModelsAndLoras.js";

describe("project LoRA promotion", () => {
  it("posts the source scope and project, refreshes the catalog, and rejects other scopes", async () => {
    global.IS_REACT_ACT_ENVIRONMENT = true;
    let actions;
    const refresh = vi.fn().mockResolvedValue(undefined);
    const lora = { id: "my/adapter", scope: "project" };
    const promoted = { ...lora, scope: "global" };
    apiFetchMock.mockResolvedValue(promoted);
    function Harness() {
      actions = useModelsAndLoras({
        token: "token", activeProject: { id: "source" }, activeProjectRef: { current: { id: "source" } },
        setError: vi.fn(), setLoraError: vi.fn(), setJobs: vi.fn(), setActiveView: vi.fn(),
        refreshDataWithLoraOverlay: refresh,
      });
      return null;
    }
    const root = createRoot(document.createElement("div"));
    try {
      await act(async () => root.render(<Harness />));
      await act(async () => expect(actions.promoteLora(lora)).resolves.toEqual(promoted));
      expect(apiFetchMock).toHaveBeenCalledWith("/api/v1/loras/my%2Fadapter/promote?projectId=source&scope=project", "token", { method: "POST" });
      expect(refresh).toHaveBeenCalledWith("source");
      await expect(actions.promoteLora(promoted)).rejects.toThrow("Select a project LoRA first");
      expect(apiFetchMock).toHaveBeenCalledTimes(1);
    } finally {
      await act(async () => root.unmount());
    }
  });
});
