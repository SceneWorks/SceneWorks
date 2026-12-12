import React, { act } from "react";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { mountRoot, unmountRoot } from "../testUtils/dom.js";
import { PromptBatchStatus } from "../components/PromptBatchStatus.jsx";
import { PROMPT_BATCH_NO_PROJECT, PROMPT_BATCH_RUNNING, usePromptBatchRun } from "./usePromptBatchRun.js";

// SW-7479: the studio side of a Batch Roulette run, with a stub controller in place of the app's
// background batch.
let root;
let container;
let batch;

beforeEach(() => {
  globalThis.IS_REACT_ACT_ENVIRONMENT = true;
  ({ root, container } = mountRoot());
});
afterEach(() => unmountRoot(root, container));

const RESULT = { mode: "batch", prompts: [{ prompt: "a fox", negativePrompt: "" }, { prompt: "a heron", negativePrompt: "" }] };

function controller(batchRun = null) {
  return { batchRun, batchRunProgress: null, runBatch: vi.fn(), cancelBatchRun: vi.fn(), replaceBatchRun: vi.fn() };
}

function Studio({ settings, prepare }) {
  batch = usePromptBatchRun({ ...settings, prepare });
  return <PromptBatchStatus batch={batch} noun="videos" />;
}

async function render(settings, prepare = ({ prompts }) => ({ requests: prompts.map(({ prompt }) => ({ prompt })), renders: prompts.length, createJob: vi.fn() })) {
  await act(async () => root.render(<Studio prepare={prepare} settings={settings} />));
}

it("says why a batch did not start while one is still queueing, and runs nothing", async () => {
  const running = controller({ submitting: true });
  const prepare = vi.fn();
  await render({ controller: running, activeProject: { id: "p" }, settledKey: "m" }, prepare);
  await act(async () => batch.queue(RESULT));
  expect(container.querySelector('[role="alert"]').textContent).toBe(PROMPT_BATCH_RUNNING);
  expect(prepare).not.toHaveBeenCalled();
  expect(running.runBatch).not.toHaveBeenCalled();
});

it("says why a batch did not start with no project open", async () => {
  const idle = controller();
  await render({ controller: idle, activeProject: null, settledKey: "m" });
  await act(async () => batch.queue(RESULT));
  expect(container.querySelector('[role="alert"]').textContent).toBe(PROMPT_BATCH_NO_PROJECT);
  expect(idle.runBatch).not.toHaveBeenCalled();
});

it("shows the studio's refusal from prepare", async () => {
  const idle = controller();
  await render({ controller: idle, activeProject: { id: "p" }, settledKey: "m" }, () => ({ error: "attach a start frame first." }));
  await act(async () => batch.queue(RESULT));
  expect(container.querySelector('[role="alert"]').textContent).toBe("Batch Roulette did not start: attach a start frame first.");
  expect(idle.runBatch).not.toHaveBeenCalled();
});

it("hands the built requests to the controller with the shared runtime and active-job limit", async () => {
  const idle = controller();
  await render({ controller: idle, activeProject: { id: "p" }, settledKey: "m" });
  await act(async () => batch.queue(RESULT));
  expect(idle.runBatch).toHaveBeenCalledTimes(1);
  const plan = idle.runBatch.mock.calls[0][0];
  expect(plan).toMatchObject({ batchJobCount: 2, requests: [{ prompt: "a fox" }, { prompt: "a heron" }], BATCH_ACTIVE_JOB_LIMIT: 1000 });
  expect(typeof (await plan.loadRuntime()).createBatchRuntime).toBe("function");
});

// Like a studio: a model change resets the model's defaults in an effect, after the render that
// switched the model.
function ModelStudio({ ctrl, onReady }) {
  const [model, setModel] = React.useState("old");
  const [duration, setDuration] = React.useState(8);
  React.useEffect(() => setDuration(model === "old" ? 8 : 10), [model]);
  batch = usePromptBatchRun({
    controller: ctrl, activeProject: { id: "p" }, settledKey: model,
    prepare: ({ prompts }) => ({ requests: prompts.map(({ prompt }) => ({ prompt, model, duration })), renders: prompts.length, createJob: vi.fn() }),
  });
  onReady(setModel);
  return null;
}

it("after a model switch, builds the run with the new model's defaults, not the old model's", async () => {
  const idle = controller();
  let setModel;
  await act(async () => root.render(<ModelStudio ctrl={idle} onReady={(set) => { setModel = set; }} />));
  // A main-navigation return switches the model and queues the batch in the same update.
  await act(async () => {
    setModel("new");
    batch.queue(RESULT);
  });
  expect(idle.runBatch).toHaveBeenCalledTimes(1);
  expect(idle.runBatch.mock.calls[0][0].requests).toEqual([
    { prompt: "a fox", model: "new", duration: 10 },
    { prompt: "a heron", model: "new", duration: 10 },
  ]);
});
