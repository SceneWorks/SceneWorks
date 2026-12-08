// The dropped-workflow offer loads on its first request (SW-7470): App records drop and asset
// requests, loads WorkflowDropHost, and the host hands each request to `useWorkflowDrop` once.
import React, { act } from "react";
import { createRoot } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { settleLazyImports } from "../testUtils/dom.js";

const workflowDrop = vi.hoisted(() => ({
  offer: null,
  handleDroppedFile: vi.fn(),
  offerAssetWorkflow: vi.fn(),
}));
vi.mock("../hooks/useWorkflowDrop.js", () => ({
  useWorkflowDrop: () => ({
    ...workflowDrop,
    importState: { busy: false, done: false, error: "" },
    missing: {},
    dismiss: vi.fn(),
    importImage: vi.fn(),
    useWorkflow: vi.fn(),
  }),
}));
vi.mock("./WorkflowDropPanel.jsx", () => ({
  WorkflowDropPanel: () => <div className="workflow-drop-panel-stub" />,
}));

import { WorkflowDropHost } from "./WorkflowDropHost.jsx";
import { useWorkflowDropRequests } from "../hooks/useWorkflowDropRequests.js";

describe("WorkflowDropHost", () => {
  let container;
  let root;

  beforeEach(() => {
    global.IS_REACT_ACT_ENVIRONMENT = true;
    workflowDrop.offer = null;
    workflowDrop.handleDroppedFile.mockClear();
    workflowDrop.offerAssetWorkflow.mockClear();
    container = document.createElement("div");
    document.body.appendChild(container);
    root = createRoot(container);
  });

  afterEach(async () => {
    await act(async () => root.unmount());
    container.remove();
  });

  const host = (props) => (
    <WorkflowDropHost canImport options={{ projectId: "p1" }} panelAssets={[]} visible {...props} />
  );

  it("hands each request to the hook once, by kind", async () => {
    const file = new File(["x"], "shared.png", { type: "image/png" });
    await act(async () => root.render(host({ request: { id: 1, kind: "file", target: file, projectId: "p1" } })));
    expect(workflowDrop.handleDroppedFile).toHaveBeenCalledExactlyOnceWith(file);
    // A re-render with the same request does not run it again.
    await act(async () => root.render(host({ request: { id: 1, kind: "file", target: file, projectId: "p1" } })));
    expect(workflowDrop.handleDroppedFile).toHaveBeenCalledTimes(1);

    const asset = { id: "asset-1" };
    await act(async () => root.render(host({ request: { id: 2, kind: "asset", target: asset, projectId: "p1" } })));
    expect(workflowDrop.offerAssetWorkflow).toHaveBeenCalledExactlyOnceWith(asset);
  });

  it("drops a request made in another project, as the hook drops an in-flight one", async () => {
    await act(async () => root.render(host({ request: { id: 1, kind: "asset", target: { id: "a" }, projectId: "p0" } })));
    expect(workflowDrop.offerAssetWorkflow).not.toHaveBeenCalled();
  });

  it("shows an open offer only while a shell is on screen", async () => {
    workflowDrop.offer = { share: {}, report: null, error: "" };
    await act(async () => root.render(host({ request: null, visible: false })));
    expect(container.querySelector(".workflow-drop-panel-stub")).toBeNull();
    await act(async () => root.render(host({ request: null, visible: true })));
    expect(container.querySelector(".workflow-drop-panel-stub")).toBeTruthy();
  });
});

describe("useWorkflowDropRequests", () => {
  let container;
  let root;
  let latest;

  function Probe(props) {
    latest = useWorkflowDropRequests(props);
    return null;
  }

  beforeEach(() => {
    global.IS_REACT_ACT_ENVIRONMENT = true;
    container = document.createElement("div");
    document.body.appendChild(container);
    root = createRoot(container);
  });

  afterEach(async () => {
    await act(async () => root.unmount());
    container.remove();
  });

  it("records nothing and loads nothing before the access gate opens", async () => {
    await act(async () => root.render(<Probe enabled={false} projectId="p1" />));
    await act(async () => latest.handleDroppedFile(new File(["x"], "a.png")));
    await settleLazyImports();
    expect(latest.request).toBeNull();
    expect(latest.Host).toBeNull();
  });

  it("loads the host on the first request and keeps the latest request with its project", async () => {
    await act(async () => root.render(<Probe enabled projectId="p1" />));
    expect(latest.Host).toBeNull();
    const asset = { id: "asset-1" };
    await act(async () => {
      latest.handleDroppedFile(new File(["x"], "a.png"));
      latest.offerAssetWorkflow(asset);
    });
    await settleLazyImports();
    await act(async () => {});
    expect(latest.request).toEqual({ id: 2, kind: "asset", target: asset, projectId: "p1" });
    expect(latest.Host).toBe(WorkflowDropHost);
  });
});
