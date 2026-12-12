import { beforeEach, describe, expect, it, vi } from "vitest";

import { apiFetch } from "./api.js";
import { CREATE_JOB_DEFINITIONS, createJobSubmissionGroup, makeCreateJob } from "./createJob.js";
import {
  createModelLibraryGate,
  setModelLibraryHandler,
  MODEL_LIBRARY_UNAVAILABLE_CODE,
} from "./modelLibrary.js";

vi.mock("./api.js", () => ({
  apiFetch: vi.fn(),
}));

const project = { id: "project-7", name: "Project Seven" };

const cases = [
  {
    key: "video",
    args: [{ prompt: "video" }, { navigateToQueue: true }],
    path: "/api/v1/video/jobs",
    body: {
      prompt: "video",
      projectId: "project-7",
      projectName: "Project Seven",
      requestedGpu: "gpu-2",
    },
  },
  {
    key: "audio",
    args: [{ prompt: "audio" }],
    path: "/api/v1/audio/jobs",
    body: {
      prompt: "audio",
      projectId: "project-7",
      projectName: "Project Seven",
      requestedGpu: "gpu-2",
    },
  },
  {
    key: "image",
    args: [{ prompt: "image" }],
    path: "/api/v1/image/jobs",
    body: {
      prompt: "image",
      projectId: "project-7",
      projectName: "Project Seven",
      requestedGpu: "gpu-2",
    },
  },
  {
    key: "videoUpscale",
    args: [{ sourceAssetId: "asset-1", factor: 2 }],
    path: "/api/v1/jobs",
    body: {
      type: "video_upscale",
      projectId: "project-7",
      projectName: "Project Seven",
      requestedGpu: "gpu-2",
      payload: { sourceAssetId: "asset-1", factor: 2, projectId: "project-7" },
    },
  },
  {
    key: "vqa",
    args: [{ id: "asset-2" }, "What is here?", 384],
    path: "/api/v1/image/vqa/jobs",
    body: {
      projectId: "project-7",
      projectName: "Project Seven",
      sourceAssetId: "asset-2",
      question: "What is here?",
      maxNewTokens: 384,
      requestedGpu: "gpu-2",
    },
  },
  {
    key: "interleave",
    args: [{ prompt: "sequence", assetIds: ["a", "b"] }],
    path: "/api/v1/image/interleave/jobs",
    body: {
      prompt: "sequence",
      assetIds: ["a", "b"],
      projectId: "project-7",
      projectName: "Project Seven",
      requestedGpu: "gpu-2",
    },
  },
  {
    key: "vectorPrompt",
    args: [{ rasterModel: "raster-a", vectorModel: "vector-b", prompt: "a logo" }],
    path: "/api/v1/image/vectorize/prompt/jobs",
    body: {
      rasterModel: "raster-a", vectorModel: "vector-b", prompt: "a logo",
      projectId: "project-7", projectName: "Project Seven", requestedGpu: "gpu-2",
    },
  },
];

describe("makeCreateJob", () => {
  beforeEach(() => {
    apiFetch.mockReset();
  });

  it("surfaces the authoritative server refusal without trusting client catalog facts", async () => {
    const refusal = { code: "invalid_generation_option", field: "width", detail: "width exceeds the model limit" };
    apiFetch.mockRejectedValue(Object.assign(new Error(refusal.detail), refusal));
    const setError = vi.fn();
    const creator = makeCreateJob({
      definition: CREATE_JOB_DEFINITIONS.image,
      token: "token-1",
      project,
      requestedGpu: "auto",
      setJobs: vi.fn(),
      setError,
    });

    await expect(creator.withResult([{ model: "model-a", width: 2048 }])).resolves.toMatchObject({
      error: refusal.detail,
    });
    expect(apiFetch).toHaveBeenCalledOnce();
    expect(setError).toHaveBeenCalledWith(refusal.detail);
  });

  it.each(cases)("preserves the $key route and request body", async ({ key, args, path, body }) => {
    const job = { id: `job-${key}`, status: "queued", createdAt: "2026-07-25T12:00:00Z" };
    apiFetch.mockResolvedValue(job);
    const setError = vi.fn();
    let jobs = [];
    const creator = makeCreateJob({
      definition: CREATE_JOB_DEFINITIONS[key],
      token: "token-1",
      project,
      requestedGpu: "gpu-2",
      setJobs: (update) => {
        jobs = update(jobs);
      },
      setError,
    });

    await expect(creator(...args)).resolves.toBe(job);
    expect(apiFetch).toHaveBeenCalledWith(path, "token-1", {
      method: "POST",
      body: JSON.stringify(body),
    });
    expect(jobs).toEqual([job]);
    expect(setError).toHaveBeenLastCalledWith("");
  });

  it("keeps per-creator post-success behavior", async () => {
    apiFetch.mockResolvedValue({
      id: "job-video",
      status: "queued",
      createdAt: "2026-07-25T12:00:00Z",
    });
    const afterCreate = vi.fn();
    const creator = makeCreateJob({
      definition: CREATE_JOB_DEFINITIONS.video,
      token: "",
      project,
      requestedGpu: "auto",
      setJobs: vi.fn(),
      setError: vi.fn(),
      afterCreate,
    });
    const options = { navigateToQueue: true };

    await creator({ prompt: "go" }, options);

    expect(afterCreate).toHaveBeenCalledWith(
      expect.objectContaining({ id: "job-video" }),
      { prompt: "go" },
      options,
    );
  });

  it("can hold or cancel a request before the POST", async () => {
    const beforeCreate = vi.fn(async () => false);
    const creator = makeCreateJob({
      definition: CREATE_JOB_DEFINITIONS.image,
      token: "",
      project,
      requestedGpu: "auto",
      setJobs: vi.fn(),
      setError: vi.fn(),
      beforeCreate,
    });
    const payload = { prompt: "wait for the decision" };

    await expect(creator(payload)).resolves.toBeNull();

    expect(beforeCreate).toHaveBeenCalledWith(payload);
    expect(apiFetch).not.toHaveBeenCalled();
  });

  it("retains the missing-project and request-error contracts", async () => {
    const setError = vi.fn();
    const missingProjectCreator = makeCreateJob({
      definition: CREATE_JOB_DEFINITIONS.image,
      token: "",
      project: null,
      requestedGpu: "auto",
      setJobs: vi.fn(),
      setError,
    });
    await expect(missingProjectCreator({ prompt: "x" })).resolves.toBeNull();
    expect(setError).toHaveBeenLastCalledWith("Create or open a project first.");
    expect(apiFetch).not.toHaveBeenCalled();

    apiFetch.mockRejectedValue(new Error("network down"));
    const failingCreator = makeCreateJob({
      definition: CREATE_JOB_DEFINITIONS.image,
      token: "",
      project,
      requestedGpu: "auto",
      setJobs: vi.fn(),
      setError,
    });
    await expect(failingCreator({ prompt: "x" })).resolves.toBeNull();
    expect(setError).toHaveBeenLastCalledWith("network down");
  });

  it("holds 15 grouped requests behind one generation confirmation", async () => {
    let decide;
    const beforeCreate = vi.fn(() => new Promise((resolve) => { decide = resolve; }));
    apiFetch.mockImplementation(async (_path, _token, { body }) => ({ id: JSON.parse(body).prompt }));
    const creator = makeCreateJob({ definition: CREATE_JOB_DEFINITIONS.image, token: "", project,
      requestedGpu: "auto", setJobs: vi.fn(), setError: vi.fn(), beforeCreate });
    const submissionGroup = createJobSubmissionGroup();
    const pending = Array.from({ length: 15 }, (_, index) => creator.withResult([{ prompt: String(index) }], { submissionGroup }));
    expect(beforeCreate).toHaveBeenCalledTimes(1);
    expect(apiFetch).not.toHaveBeenCalled();
    decide(true);
    expect((await Promise.all(pending)).map((result) => result.job.id)).toEqual(Array.from({ length: 15 }, (_, index) => String(index)));
    expect(beforeCreate).toHaveBeenCalledTimes(1);
    expect(apiFetch).toHaveBeenCalledTimes(15);
  });

  it("cancels grouped submissions when generation confirmation is declined", async () => {
    const beforeCreate = vi.fn(async () => false);
    const creator = makeCreateJob({ definition: CREATE_JOB_DEFINITIONS.image, token: "", project,
      requestedGpu: "auto", setJobs: vi.fn(), setError: vi.fn(), beforeCreate });
    const submissionGroup = createJobSubmissionGroup();
    const results = await Promise.all(["first", "second"].map((prompt) => creator.withResult([{ prompt }], { submissionGroup })));
    expect(results.every((result) => result.cancelled && !result.job)).toBe(true);
    expect(beforeCreate).toHaveBeenCalledTimes(1);
    expect(apiFetch).not.toHaveBeenCalled();
  });

  it("cancels all grouped requests while generation confirmation remains open", async () => {
    const controller = new AbortController();
    const beforeCreate = vi.fn(() => new Promise(() => {}));
    const creator = makeCreateJob({ definition: CREATE_JOB_DEFINITIONS.image, token: "", project,
      requestedGpu: "auto", setJobs: vi.fn(), setError: vi.fn(), beforeCreate });
    const submissionGroup = createJobSubmissionGroup();
    const pending = ["first", "second"].map((prompt) => creator.withResult([{ prompt }], { submissionGroup, signal: controller.signal }));
    controller.abort();
    expect((await Promise.all(pending)).every((result) => result.cancelled)).toBe(true);
    expect(beforeCreate).toHaveBeenCalledTimes(1);
    expect(apiFetch).not.toHaveBeenCalled();
  });

  it("does not POST an already-aborted detailed request without a confirmation callback", async () => {
    const controller = new AbortController();
    controller.abort();
    const creator = makeCreateJob({ definition: CREATE_JOB_DEFINITIONS.image, token: "", project,
      requestedGpu: "auto", setJobs: vi.fn(), setError: vi.fn() });
    expect(await creator.withResult([{ prompt: "stopped" }], { signal: controller.signal })).toEqual({ cancelled: true });
    expect(apiFetch).not.toHaveBeenCalled();
  });

  // sc-19709. The end-to-end shape of the recovery, at the one choke point every generation
  // submission passes through: a typed unavailable-library rejection becomes a prompt (not an
  // error banner), and resuming it re-POSTs the SAME submission exactly once.
  describe("unavailable model library", () => {
    function unavailableRejection() {
      return {
        code: MODEL_LIBRARY_UNAVAILABLE_CODE,
        message: "Model 'z_image' is installed on an external model library…",
        context: {
          schemaVersion: 1,
          availability: "installed_external_unavailable",
          modelId: "z_image",
          modelName: "Z-Image",
          configuredLibraryPath: "/Volumes/Models/hf/hub",
          expectedLibraryPath: "/Volumes/Models/hf/hub",
          expectedVolumeId: "macos-volume:abc",
        },
      };
    }

    it("shares one recovery dialog and retries every concurrent submission with its own payload", async () => {
      let available = false;
      apiFetch.mockImplementation(async (_path, _token, { body }) => {
        if (!available) throw unavailableRejection();
        return { id: JSON.parse(body).prompt, status: "queued" };
      });
      const gate = createModelLibraryGate({ probe: async () => ({ available: true }) });
      const block = vi.fn(gate.block);
      const unregister = setModelLibraryHandler(block);
      try {
        const creator = makeCreateJob({ definition: CREATE_JOB_DEFINITIONS.image, token: "", project,
          requestedGpu: "auto", setJobs: vi.fn(), setError: vi.fn() });
        const submissionGroup = createJobSubmissionGroup();
        const pending = ["first", "second", "third"].map((prompt) => creator.withResult([{ prompt }], { submissionGroup }));
        await vi.waitFor(() => expect(block).toHaveBeenCalledTimes(1));
        available = true;
        await gate.retry();
        const results = await Promise.all(pending);
        expect(results.map((result) => result.job.id)).toEqual(["first", "second", "third"]);
        expect(apiFetch).toHaveBeenCalledTimes(6);
        expect(block).toHaveBeenCalledTimes(1);
        expect(submissionGroup.recovery).toBeNull();
      } finally { unregister(); }
    });

    it("stops all grouped requests when the shared recovery dialog is cancelled", async () => {
      apiFetch.mockRejectedValue(unavailableRejection());
      const gate = createModelLibraryGate({ probe: async () => ({ available: true }) });
      const block = vi.fn(gate.block);
      const unregister = setModelLibraryHandler(block);
      try {
        const creator = makeCreateJob({ definition: CREATE_JOB_DEFINITIONS.image, token: "", project,
          requestedGpu: "auto", setJobs: vi.fn(), setError: vi.fn() });
        const submissionGroup = createJobSubmissionGroup();
        const pending = ["first", "second"].map((prompt) => creator.withResult([{ prompt }], { submissionGroup }));
        await vi.waitFor(() => expect(block).toHaveBeenCalledTimes(1));
        gate.cancel();
        const results = await Promise.all(pending);
        expect(results.every((result) => result.stop && !result.job)).toBe(true);
        expect(apiFetch).toHaveBeenCalledTimes(2);
        expect(submissionGroup.recovery).toBeNull();
      } finally { unregister(); }
    });

    it("keeps recovery cancellation terminal when another POST fails later", async () => {
      const rejections = [];
      apiFetch.mockImplementation(() => new Promise((_resolve, reject) => rejections.push(reject)));
      const gate = createModelLibraryGate({ probe: async () => ({ available: true }) });
      const block = vi.fn(gate.block);
      const unregister = setModelLibraryHandler(block);
      try {
        const creator = makeCreateJob({ definition: CREATE_JOB_DEFINITIONS.image, token: "", project,
          requestedGpu: "auto", setJobs: vi.fn(), setError: vi.fn() });
        const submissionGroup = createJobSubmissionGroup();
        const first = creator.withResult([{ prompt: "first" }], { submissionGroup });
        const late = creator.withResult([{ prompt: "late" }], { submissionGroup });
        rejections[0](unavailableRejection());
        await vi.waitFor(() => expect(block).toHaveBeenCalledTimes(1));
        gate.cancel();
        expect((await first).stop).toBe(true);
        expect(submissionGroup.recovery).toBeNull();
        rejections[1](unavailableRejection());
        expect((await late).stop).toBe(true);
        expect(gate.getState().status).toBe("idle");
        await gate.retry();
        expect((await creator.withResult([{ prompt: "tail" }], { submissionGroup })).stop).toBe(true);
        expect(apiFetch).toHaveBeenCalledTimes(2);
        expect(block).toHaveBeenCalledTimes(1);
        // A new user-owned batch gets a new decision, rather than inheriting abandonment.
        apiFetch.mockResolvedValueOnce({ id: "fresh", status: "queued" });
        expect((await creator.withResult([{ prompt: "fresh" }], { submissionGroup: createJobSubmissionGroup() })).job.id).toBe("fresh");
      } finally { unregister(); }
    });

    it("opens no recovery dialog for POST failures delivered after batch cancellation", async () => {
      const rejections = [];
      apiFetch.mockImplementation(() => new Promise((_resolve, reject) => rejections.push(reject)));
      const gate = createModelLibraryGate({ probe: async () => ({ available: true }) });
      const block = vi.fn(gate.block);
      const unregister = setModelLibraryHandler(block);
      try {
        const controller = new AbortController();
        const creator = makeCreateJob({ definition: CREATE_JOB_DEFINITIONS.image, token: "", project,
          requestedGpu: "auto", setJobs: vi.fn(), setError: vi.fn() });
        const submissionGroup = createJobSubmissionGroup();
        const pending = ["first", "second"].map((prompt) => creator.withResult([{ prompt }], { submissionGroup, signal: controller.signal }));
        controller.abort();
        rejections.forEach((reject) => reject(unavailableRejection()));
        expect((await Promise.all(pending)).every((result) => result.cancelled)).toBe(true);
        expect(block).not.toHaveBeenCalled();
        expect(apiFetch).toHaveBeenCalledTimes(2);
      } finally { unregister(); }
    });

    it("can reopen shared recovery after a retry is refused without waiting on itself", async () => {
      let available = false;
      apiFetch.mockImplementation(async (_path, _token, { body }) => {
        if (!available) throw unavailableRejection();
        return { id: JSON.parse(body).prompt, status: "queued" };
      });
      const gate = createModelLibraryGate({ probe: async () => ({ available: true }) });
      const block = vi.fn(gate.block);
      const unregister = setModelLibraryHandler(block);
      try {
        const creator = makeCreateJob({ definition: CREATE_JOB_DEFINITIONS.image, token: "", project,
          requestedGpu: "auto", setJobs: vi.fn(), setError: vi.fn() });
        const submissionGroup = createJobSubmissionGroup();
        const pending = ["first", "second"].map((prompt) => creator.withResult([{ prompt }], { submissionGroup }));
        await vi.waitFor(() => expect(block).toHaveBeenCalledTimes(1));
        const firstRetry = gate.retry();
        await vi.waitFor(() => expect(block).toHaveBeenCalledTimes(2));
        available = true;
        await gate.retry();
        await firstRetry;
        expect((await Promise.all(pending)).map((result) => result.job.id)).toEqual(["first", "second"]);
        expect(apiFetch).toHaveBeenCalledTimes(5);
      } finally { unregister(); }
    });

    it("hands the blocked submission to the prompt and resumes it exactly once", async () => {
      const job = { id: "job-image", status: "queued", createdAt: "2026-07-25T12:00:00Z" };
      apiFetch.mockRejectedValueOnce(unavailableRejection()).mockResolvedValue(job);
      const probe = vi.fn(async () => ({ available: true }));
      const gate = createModelLibraryGate({ probe });
      const unregister = setModelLibraryHandler(gate.block);
      const setError = vi.fn();
      let jobs = [];
      const creator = makeCreateJob({
        definition: CREATE_JOB_DEFINITIONS.image,
        token: "token-1",
        project,
        requestedGpu: "gpu-2",
        setJobs: (update) => {
          jobs = update(jobs);
        },
        setError,
      });

      await expect(creator({ prompt: "a lighthouse" })).resolves.toBeNull();
      // No raw error surface: the prompt owns it, and it names the model from the typed context.
      expect(setError).not.toHaveBeenCalledWith(
        expect.stringContaining("external model library"),
      );
      expect(gate.getState()).toMatchObject({ status: "blocked" });
      expect(gate.getState().context.modelName).toBe("Z-Image");
      expect(apiFetch).toHaveBeenCalledTimes(1);

      // Reconnect: the queued submission resumes, and the double-click plus a concurrent
      // reconnect event produce ONE additional POST, not three.
      const resumed = await Promise.all([gate.retry(), gate.retry(), gate.retry({ auto: true })]);
      expect(resumed.filter(Boolean)).toEqual([job]);
      expect(apiFetch).toHaveBeenCalledTimes(2);
      expect(apiFetch).toHaveBeenLastCalledWith("/api/v1/image/jobs", "token-1", {
        method: "POST",
        body: JSON.stringify({
          prompt: "a lighthouse",
          projectId: "project-7",
          projectName: "Project Seven",
          requestedGpu: "gpu-2",
        }),
      });
      expect(jobs).toEqual([job]);
      unregister();
    });

    it("awaits one owned retry for a detailed submission", async () => {
      const job = { id: "recovered", status: "queued" };
      apiFetch.mockRejectedValueOnce(unavailableRejection()).mockResolvedValue(job);
      const gate = createModelLibraryGate({ probe: async () => ({ available: true }) });
      const unregister = setModelLibraryHandler(gate.block);
      const creator = makeCreateJob({
        definition: CREATE_JOB_DEFINITIONS.image, token: "", project, requestedGpu: "auto",
        setJobs: vi.fn(), setError: vi.fn(),
      });
      const result = creator.withResult([{ prompt: "x" }]);
      await vi.waitFor(() => expect(gate.getState().status).toBe("blocked"));
      await Promise.all([gate.retry(), gate.retry()]);
      await expect(result).resolves.toEqual({ job });
      expect(apiFetch).toHaveBeenCalledTimes(2);
      unregister();
    });

    it("releases a detailed submission when the dialog is cancelled during a probe", async () => {
      apiFetch.mockRejectedValue(unavailableRejection());
      let finishProbe;
      const gate = createModelLibraryGate({ probe: () => new Promise((resolve) => { finishProbe = resolve; }) });
      const unregister = setModelLibraryHandler(gate.block);
      const creator = makeCreateJob({ definition: CREATE_JOB_DEFINITIONS.image, token: "", project,
        requestedGpu: "auto", setJobs: vi.fn(), setError: vi.fn() });
      const result = creator.withResult([{ prompt: "x" }]);
      await vi.waitFor(() => expect(gate.getState().status).toBe("blocked"));
      const retry = gate.retry();
      gate.cancel();
      await expect(result).resolves.toEqual({ error: expect.stringContaining("external model library"), stop: true });
      finishProbe({ available: true });
      await retry;
      expect(apiFetch).toHaveBeenCalledTimes(1);
      unregister();
    });

    it("leaves no queued submission behind when the prompt is cancelled", async () => {
      apiFetch.mockRejectedValue(unavailableRejection());
      const gate = createModelLibraryGate({ probe: async () => ({ available: true }) });
      const unregister = setModelLibraryHandler(gate.block);
      const creator = makeCreateJob({
        definition: CREATE_JOB_DEFINITIONS.image,
        token: "",
        project,
        requestedGpu: "auto",
        setJobs: vi.fn(),
        setError: vi.fn(),
      });

      await creator({ prompt: "x" });
      gate.cancel();
      expect(gate.getState()).toMatchObject({ status: "idle", context: null });
      apiFetch.mockClear();
      await gate.retry();
      expect(apiFetch).not.toHaveBeenCalled();
      unregister();
    });

    it("still reports ordinary failures when no prompt is registered", async () => {
      apiFetch.mockRejectedValue(unavailableRejection());
      const setError = vi.fn();
      const creator = makeCreateJob({
        definition: CREATE_JOB_DEFINITIONS.image,
        token: "",
        project,
        requestedGpu: "auto",
        setJobs: vi.fn(),
        setError,
      });
      await expect(creator({ prompt: "x" })).resolves.toBeNull();
      expect(setError).toHaveBeenCalledWith(
        "Model 'z_image' is installed on an external model library…",
      );
    });
  });

  describe("below-minimum submit warnings (SW-7417 / AC2 / AC3)", () => {
    it("surfaces job.memoryWarning in detailed submit results, onWarning, and submit listeners", async () => {
      const { subscribeJobSubmitWarnings } = await import("./api/jobs.js");
      const { retainPageJobs } = await import("./pageJobState.js");
      const { trainingApi } = await import("./api/trainingResources.js");

      const memoryWarning = {
        minimumBytes: 3_895_459_840,
        basis: "measured",
        budgetBytes: 1_073_741_824,
        domain: "device_vram",
        phase: "submit",
        backend: "candle",
        model: "minimax_h3_image",
        tier: "bf16",
        message: "minimax_h3_image (bf16) needs at least 3.6 GiB (measured), above the capacity of 1.0 GiB. It may run out of memory.",
      };
      const job = { id: "job-warn-submit", type: "image_generate", status: "queued", payload: { model: "minimax_h3_image" }, result: {}, memoryWarning };
      apiFetch.mockResolvedValueOnce(job);

      const onWarning = vi.fn();
      const listener = vi.fn();
      const unsubscribe = subscribeJobSubmitWarnings(listener);
      try {
        const creator = makeCreateJob({
          definition: CREATE_JOB_DEFINITIONS.image,
          token: "tok",
          project,
          requestedGpu: "auto",
          setJobs: vi.fn(),
          setError: vi.fn(),
          onWarning,
        });
        const result = await creator.withResult([{ model: "minimax_h3_image", width: 1024, height: 1024 }]);
        expect(result).toEqual({ job, memoryWarning, warning: memoryWarning.message });
        expect(onWarning).toHaveBeenCalledWith(memoryWarning.message, job);
        expect(listener).toHaveBeenCalledWith(memoryWarning, job, memoryWarning.message);

        // Verify pageJobState preserves top-level memoryWarning even when payload is stripped (E5).
        const retained = retainPageJobs([job], { route: "Audio", projectId: project.id });
        expect(retained[0].payload).toEqual({});
        expect(retained[0].memoryWarning).toEqual(memoryWarning);

        // Verify trainingApi POST jobs also notify submit warning listeners.
        const trainJob = { id: "train-warn-1", type: "lora_train", status: "queued", memoryWarning };
        apiFetch.mockResolvedValueOnce(trainJob);
        listener.mockClear();
        const createdTrain = await trainingApi.jobs(project.id, "tok", { method: "POST", body: "{}" });
        expect(createdTrain).toEqual(trainJob);
        expect(listener).toHaveBeenCalledWith(memoryWarning, trainJob, memoryWarning.message);
      } finally {
        unsubscribe();
      }
    });
  });
});
