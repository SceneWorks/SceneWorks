import React, { act } from "react";
import { expect, it, vi } from "vitest";
import { projectsApi } from "../../api/projectsResources.js";
import { MAX_TERMINAL_JOBS } from "../../sorters.js";
import { click, mountRoot, unmountRoot } from "../../testUtils/dom.js";
import { useLongVideoHistory } from "./useLongVideoHistory.js";

const emptyQueue = [];

function History() {
  const history = useLongVideoHistory("project", "token", emptyQueue);
  return (
    <>
      <output>{history.jobs.length} · {history.jobs.at(-1)?.id}</output>
      {history.loadOlder ? <button onClick={history.loadOlder}>Load older runs</button> : null}
    </>
  );
}

it("keeps explicitly loaded attempts beyond the Queue terminal limit", async () => {
  const saved = Array.from({ length: MAX_TERMINAL_JOBS + 1 }, (_, index) => ({
    id: `run-${index}`,
    projectId: "project",
    status: "completed",
    createdAt: new Date(Date.UTC(2026, 0, 1) - index * 1000).toISOString(),
  }));
  const request = vi.spyOn(projectsApi, "longVideoHistory").mockImplementation(async (_project, _token, { before }) => {
    const start = before ? saved.findIndex((job) => job.id === before) + 1 : 0;
    const jobs = saved.slice(start, start + 100);
    return { jobs, ...(start + jobs.length < saved.length ? { nextBefore: jobs.at(-1).id } : {}) };
  });
  window.IS_REACT_ACT_ENVIRONMENT = true;
  const { root, container } = mountRoot();
  try {
    await act(async () => root.render(<History />));
    for (let page = 1; page < Math.ceil(saved.length / 100); page += 1) {
      await click(container.querySelector("button"));
    }
    expect(container.querySelector("output").textContent).toBe(`${saved.length} · run-${MAX_TERMINAL_JOBS}`);
    expect(container.querySelector("button")).toBeNull();
  } finally {
    await unmountRoot(root, container);
    request.mockRestore();
  }
});
