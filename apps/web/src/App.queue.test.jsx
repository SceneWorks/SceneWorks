import React, { act } from "react";
import { createRoot } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { App } from "./main.jsx";
import { waitForLazyScreenImports } from "./components/LazyScreen.jsx";
import { pollJobToCompletion } from "./pollJob.js";
import { QueueScreen } from "./screens/QueueScreen.jsx";
import { qualityChoices, GPU_REQUIRED_JOB_TYPES, errorStatuses } from "./jobTypes.js";
import { withAppContext, FakeEventSource, response, settle } from "./main.testSupport.jsx";
import { isActiveWorker, isPlaceholderOnlyGpuWorker } from "./appHelpers.js";

describe("SceneWorks app shell", () => {
  let container;
  let root;

  beforeEach(() => {
    global.IS_REACT_ACT_ENVIRONMENT = true;
    container = document.createElement("div");
    document.body.appendChild(container);
    FakeEventSource.instances = [];
    window.EventSource = FakeEventSource;
    window.localStorage.clear();
    global.fetch = vi.fn((url) => {
      const path = new URL(url).pathname;
      if (path.endsWith("/health")) {
        return Promise.resolve(response({ status: "ok", authRequired: false }));
      }
      if (path.endsWith("/access")) {
        return Promise.resolve(response({ authRequired: false }));
      }
      if (path.endsWith("/jobs/events/ticket")) {
        return Promise.resolve(response({ ticket: "stream-ticket" }));
      }
      if (path.endsWith("/projects")) {
        return Promise.resolve(response([{ id: "project-default", name: "Default Project" }]));
      }
      return Promise.resolve(response([]));
    });
  });

  afterEach(() => {
    act(() => {
      root?.unmount();
    });
    container.remove();
    vi.restoreAllMocks();
  });

  it("resolves a utility waiter from the App's existing SSE snapshot", async () => {
    const initialFetch = global.fetch.getMockImplementation();
    global.fetch.mockImplementation((url, options) => {
      if (new URL(url).pathname.endsWith("/prompts/refine")) {
        return Promise.resolve(response({ id: "refine-event-job", status: "queued", revision: 1 }));
      }
      return initialFetch(url, options);
    });
    root = createRoot(container);
    await act(async () => root.render(<App />));
    await settle();
    const source = FakeEventSource.instances[0];
    expect(source).toBeTruthy();
    let completed;
    await act(async () => {
      source.onopen();
      completed = pollJobToCompletion({
        createPath: "/api/v1/prompts/refine", body: { prompt: "mist" }, token: "",
        deadlineMs: 120000, resolveResult: (job) => job.result.refinedPrompt,
      });
    });
    await act(async () => {
      source.listeners["jobs.snapshot"]({ data: JSON.stringify({ revision: 2, jobs: [{
        id: "refine-event-job", type: "prompt_refine", status: "completed", stage: "completed",
        createdAt: "2026-12-18T00:00:00Z", updatedAt: "2026-12-18T00:01:00Z", revision: 2,
        result: { refinedPrompt: "a misty dawn" },
      }] }) });
    });
    await expect(completed).resolves.toBe("a misty dawn");
    expect(global.fetch.mock.calls.some(([url]) => new URL(url).pathname.endsWith("/jobs/refine-event-job"))).toBe(false);
  });

  it("recovers an early utility completion whose result was compacted on Video Studio", async () => {
    const initialFetch = global.fetch.getMockImplementation();
    let sendCreationReceipt;
    const finished = {
      id: "early-video-refine", type: "prompt_refine", status: "completed", stage: "completed",
      createdAt: "2026-12-18T00:00:00Z", updatedAt: "2026-12-18T00:01:00Z", revision: 2,
      result: { refinedPrompt: "a misty dawn" },
    };
    global.fetch.mockImplementation((url, options) => {
      const route = new URL(url).pathname;
      if (route.endsWith("/prompts/refine")) {
        return new Promise((resolve) => { sendCreationReceipt = resolve; });
      }
      if (route.endsWith("/jobs/early-video-refine")) return Promise.resolve(response(finished));
      return initialFetch(url, options);
    });
    root = createRoot(container);
    await act(async () => root.render(<App />));
    await settle();
    await act(async () => {
      [...container.querySelectorAll(".nav-item")].find((button) => button.textContent === "Video").click();
    });
    await settle();
    const source = FakeEventSource.instances[0];
    let completed;
    await act(async () => {
      source.onopen();
      completed = pollJobToCompletion({
        createPath: "/api/v1/prompts/refine", body: { prompt: "mist" }, token: "",
        deadlineMs: 120000, resolveResult: (job) => job.result.refinedPrompt,
      });
    });
    await act(async () => {
      source.listeners["job.updated"]({ data: JSON.stringify(finished) });
    });
    expect(global.fetch.mock.calls.some(([url]) => new URL(url).pathname.endsWith("/jobs/early-video-refine"))).toBe(false);
    await act(async () => {
      sendCreationReceipt(response({ id: finished.id, status: "queued", revision: 1 }));
    });
    await expect(completed).resolves.toBe("a misty dawn");
    expect(global.fetch.mock.calls.filter(([url]) => new URL(url).pathname.endsWith("/jobs/early-video-refine"))).toHaveLength(1);
  });

  it("uses one worker-canonical quality enum across studios (no draft/final drift)", () => {
    // sc-1657: PresetManager previously used draft/balanced/final while VideoStudio
    // and the worker (video_adapters.py step maps) use fast/balanced/best, so saved
    // presets didn't match the studio control. Pin the shared values.
    expect(qualityChoices.map(([value]) => value)).toEqual(["fast", "balanced", "best"]);
    expect(qualityChoices.map(([, label]) => label)).toEqual(["Draft", "Balanced", "Final"]);
  });

  it("keeps the centralized job-type/status enums consistent", () => {
    // GPU-required job types must stay aligned with the Rust dispatch gate
    // (jobs_store.rs::job_requires_gpu); errorStatuses is terminal minus completed.
    expect(GPU_REQUIRED_JOB_TYPES.has("video_generate")).toBe(true);
    expect(GPU_REQUIRED_JOB_TYPES.has("model_download")).toBe(false);
    expect([...errorStatuses].sort()).toEqual(["canceled", "failed", "interrupted"]);
    expect(errorStatuses.has("completed")).toBe(false);
  });

  it("filters stale and placeholder-only GPU workers from the queue view", async () => {
    global.fetch.mockImplementation((url) => {
      const path = new URL(url).pathname;
      if (path.endsWith("/health")) {
        return Promise.resolve(response({ status: "ok", authRequired: false }));
      }
      if (path.endsWith("/access")) {
        return Promise.resolve(response({ authRequired: false }));
      }
      if (path.endsWith("/jobs/events/ticket")) {
        return Promise.resolve(response({ ticket: "stream-ticket" }));
      }
      if (path.endsWith("/projects")) {
        return Promise.resolve(response([{ id: "project-1", name: "Project One" }]));
      }
      if (path.endsWith("/workers")) {
        return Promise.resolve(
          response([
            {
              id: "python-gpu-0",
              gpuId: "0",
              gpuName: "Fixture GPU 0",
              status: "idle",
              capabilities: ["placeholder", "gpu", "image_generate"],
              utilization: { memoryTotalMb: 24576, memoryUsedMb: 4096, memoryFreeMb: 20480, gpuLoadPercent: 12 },
            },
            {
              id: "rust-gpu-1",
              gpuId: "1",
              gpuName: "Placeholder GPU",
              status: "idle",
              capabilities: ["placeholder", "gpu", "nvidia"],
            },
            {
              id: "stale-gpu-2",
              gpuId: "2",
              gpuName: "Stale GPU",
              status: "offline",
              capabilities: ["placeholder", "gpu", "image_generate"],
            },
            {
              id: "rust-cpu",
              gpuId: "cpu",
              gpuName: "CPU utility worker",
              status: "idle",
              capabilities: ["placeholder", "cpu", "model_download"],
            },
          ]),
        );
      }
      return Promise.resolve(response([]));
    });

    root = createRoot(container);
    await act(async () => {
      root.render(<App />);
    });
    await settle();

    await act(async () => {
      [...document.body.querySelectorAll("button")].find((button) => button.textContent === "Queue").click();
    });
    await settle();

    expect(container.textContent).toContain("Fixture GPU 0");
    expect(container.textContent).toContain("20.0 GiB");
    expect(container.textContent).toContain("4.0 GiB / 24.0 GiB");
    expect(container.textContent).toContain("12%");
    expect(container.textContent).not.toContain("CPU utility worker");
    expect(container.textContent).not.toContain("Placeholder GPU");
    expect(container.textContent).not.toContain("Stale GPU");
    expect([...document.body.querySelector("#queue-gpu").options].map((option) => option.value)).toEqual(["auto", "0"]);
  });

  it("shows queued job cancellation from the action response even when the list refresh is stale", async () => {
    const queuedJob = {
      id: "job-queued",
      type: "image_generate",
      status: "queued",
      stage: "queued",
      progress: 0,
      projectId: "project-1",
      projectName: "Project 1",
      requestedGpu: "auto",
      payload: { prompt: "mist" },
      attempts: 1,
      cancelRequested: false,
      createdAt: "2026-05-19T09:00:00Z",
      updatedAt: "2026-05-19T09:00:00Z",
    };
    const canceledJob = {
      ...queuedJob,
      status: "canceled",
      stage: "canceled",
      progress: 1,
      cancelRequested: true,
      message: "Canceled before a worker started.",
      updatedAt: "2026-05-19T09:01:00Z",
    };
    global.fetch.mockImplementation((url, options = {}) => {
      const path = new URL(url).pathname;
      if (path.endsWith("/health")) {
        return Promise.resolve(response({ status: "ok", authRequired: false }));
      }
      if (path.endsWith("/access")) {
        return Promise.resolve(response({ authRequired: false }));
      }
      if (path.endsWith("/jobs/job-queued/cancel") && options.method === "POST") {
        return Promise.resolve(response(canceledJob));
      }
      if (path.endsWith("/projects")) {
        return Promise.resolve(response([{ id: "project-1", name: "Project 1" }]));
      }
      if (path.endsWith("/workers")) {
        return Promise.resolve(response([]));
      }
      if (path.endsWith("/jobs")) {
        return Promise.resolve(response([queuedJob]));
      }
      return Promise.resolve(response([]));
    });

    root = createRoot(container);
    await act(async () => {
      root.render(<App />);
    });
    await settle();
    await act(async () => {
      [...document.body.querySelectorAll("button")].find((button) => button.textContent === "Queue").click();
    });
    await settle();

    expect(container.textContent).toContain("Queued");

    await act(async () => {
      [...document.body.querySelectorAll(".worker-progress-card__actions button")].find((button) => button.textContent === "Cancel").click();
    });
    await settle();

    expect(container.querySelector(".worker-progress-card__status.canceled").textContent).toBe("Canceled");
    expect(container.textContent).toContain("Canceled before a worker started.");
    expect(container.textContent).not.toContain("Queued");
    expect(container.textContent).not.toContain("Waiting for an available GPU worker.");
  });

  it("submits the chosen compute policy when Queue duplicates a pre-policy YuE2 job", async () => {
    const legacy = {
      id: "old-yue2", type: "audio_generate", status: "completed", attempts: 1,
      projectId: "project-1", projectName: "Project 1", requestedGpu: "auto",
      payload: {
        model: "yue2", yue2: {
          kind: "create", lyrics: "[verse]\\nla", runId: "yue2run_old", precision: "default",
        },
      },
      createdAt: "2026-05-19T09:00:00Z", updatedAt: "2026-05-19T09:00:00Z",
    };
    let duplicateBody;
    global.fetch.mockImplementation((url, options = {}) => {
      const path = new URL(url).pathname;
      if (path.endsWith("/health")) return Promise.resolve(response({ status: "ok", authRequired: false }));
      if (path.endsWith("/access")) return Promise.resolve(response({ authRequired: false }));
      if (path.endsWith("/projects")) return Promise.resolve(response([{ id: "project-1", name: "Project 1" }]));
      if (path.endsWith("/workers")) return Promise.resolve(response([]));
      if (path.endsWith("/jobs/old-yue2/duplicate")) {
        duplicateBody = JSON.parse(options.body);
        return Promise.resolve(response({ ...legacy, id: "new-yue2" }));
      }
      if (path.endsWith("/jobs")) return Promise.resolve(response([legacy]));
      return Promise.resolve(response([]));
    });
    root = createRoot(container);
    await act(async () => root.render(<App />));
    await settle();
    await act(async () => {
      [...document.body.querySelectorAll("button")].find((button) => button.textContent === "Queue").click();
    });
    await settle();
    const choice = document.body.querySelector('select[aria-label="Compute precision for duplicate"]');
    const duplicate = [...document.body.querySelectorAll("button")].find((button) => button.textContent === "Duplicate");
    expect(duplicate.disabled).toBe(true);
    await act(async () => {
      choice.value = "bf16";
      choice.dispatchEvent(new Event("change", { bubbles: true }));
    });
    await act(async () => duplicate.click());
    await settle();
    expect(duplicateBody.payloadChanges.yue2.computePolicy).toBe("bf16");
    expect(duplicateBody.payloadChanges.yue2).not.toHaveProperty("precision");
    expect(duplicateBody.payloadChanges).toHaveProperty("duplicatedAt");
  });

  it("keeps fresher SSE job state when a post-action refresh returns stale data", async () => {
    const failedJob = {
      id: "job-failed",
      type: "image_generate",
      status: "failed",
      stage: "failed",
      progress: 1,
      projectId: "project-1",
      projectName: "Project 1",
      requestedGpu: "auto",
      payload: { prompt: "mist" },
      attempts: 1,
      cancelRequested: false,
      createdAt: "2026-05-19T09:00:00Z",
      updatedAt: "2026-05-19T09:00:00Z",
    };
    const retryJob = {
      ...failedJob,
      id: "job-retry",
      status: "running",
      stage: "generating",
      progress: 0.1,
      attempts: 2,
      updatedAt: "2026-05-19T09:01:00Z",
    };
    const fresherRetryJob = {
      ...retryJob,
      progress: 0.4,
      message: "Worker advanced during refresh.",
      updatedAt: "2026-05-19T09:02:00Z",
    };
    let jobsRequestCount = 0;
    let resolvePostRetryJobs;
    const postRetryJobs = new Promise((resolve) => {
      resolvePostRetryJobs = resolve;
    });
    global.fetch.mockImplementation((url, options = {}) => {
      const path = new URL(url).pathname;
      if (path.endsWith("/health")) {
        return Promise.resolve(response({ status: "ok", authRequired: false }));
      }
      if (path.endsWith("/access")) {
        return Promise.resolve(response({ authRequired: false }));
      }
      if (path.endsWith("/jobs/job-failed/retry") && options.method === "POST") {
        return Promise.resolve(response(retryJob));
      }
      if (path.endsWith("/projects")) {
        return Promise.resolve(response([{ id: "project-1", name: "Project 1" }]));
      }
      if (path.endsWith("/workers")) {
        return Promise.resolve(response([]));
      }
      if (path.endsWith("/jobs")) {
        jobsRequestCount += 1;
        return jobsRequestCount === 1 ? Promise.resolve(response([failedJob])) : postRetryJobs;
      }
      return Promise.resolve(response([]));
    });

    root = createRoot(container);
    await act(async () => {
      root.render(<App />);
    });
    await settle();
    await act(async () => {
      [...document.body.querySelectorAll("button")].find((button) => button.textContent === "Queue").click();
    });
    await settle();

    await act(async () => {
      [...document.body.querySelectorAll(".worker-progress-card__actions button")].find((button) => button.textContent === "Retry").click();
      await Promise.resolve();
    });
    await act(async () => {
      FakeEventSource.instances[0].listeners["job.updated"]({ data: JSON.stringify(fresherRetryJob) });
    });
    await act(async () => {
      resolvePostRetryJobs(response([retryJob]));
    });
    await settle();

    expect(document.body.querySelector(".progress-track")?.getAttribute("aria-label")).toBe("40% complete");
    expect(container.textContent).toContain("Worker advanced during refresh.");
  });

  it("explains queued GPU jobs that are waiting on capability or busy workers", async () => {
    root = createRoot(container);
    await act(async () => {
      root.render(
        withAppContext(
          {
          activeProject: { id: "project-1", name: "Project 1" },
          createPlaceholderJob: (event) => event.preventDefault(),
          filteredJobs: [
            {
              id: "job-waiting",
              type: "image_generate",
              status: "queued",
              stage: "queued",
              progress: 0,
              projectId: "project-1",
              projectName: "Project 1",
              requestedGpu: "auto",
              payload: { prompt: "mist", model: "z_image_turbo" },
              attempts: 1,
            },
            {
              id: "job-blocked",
              type: "video_generate",
              status: "queued",
              stage: "queued",
              progress: 0,
              projectId: "project-1",
              projectName: "Project 1",
              requestedGpu: "auto",
              payload: { prompt: "clip" },
              attempts: 1,
            },
            {
              id: "job-download",
              type: "model_download",
              status: "downloading",
              stage: "downloading",
              progress: 0.4,
              projectId: null,
              projectName: null,
              requestedGpu: "auto",
              assignedGpu: "cpu",
              payload: {
                modelId: "qwen_image_edit",
                modelName: "Qwen Image Edit",
                repo: "Qwen/Qwen-Image-Edit",
              },
              attempts: 1,
            },
            {
              id: "job-waiting-download",
              type: "image_generate",
              status: "queued",
              stage: "queued",
              progress: 0,
              projectId: "project-1",
              projectName: "Project 1",
              requestedGpu: "auto",
              payload: { prompt: "edit", model: "qwen_image_edit" },
              attempts: 1,
            },
            {
              id: "job-dependency",
              type: "image_generate",
              status: "running",
              stage: "generating",
              progress: 0.5,
              projectId: "project-1",
              projectName: "Project 1",
              requestedGpu: "0",
              assignedGpu: "0",
              payload: { prompt: "source" },
              attempts: 1,
            },
            {
              id: "job-waiting-dependency",
              type: "image_generate",
              status: "queued",
              stage: "queued",
              progress: 0,
              projectId: "project-1",
              projectName: "Project 1",
              requestedGpu: "auto",
              payload: { prompt: "dependent", dependsOnJobId: "job-dependency" },
              attempts: 1,
            },
          ],
          gpuOptions: ["auto", "0"],
          jobAction: () => {},
          jobPrompt: "Placeholder generation",
          projectFilter: "all",
          projects: [{ id: "project-1", name: "Project 1" }],
          requestedGpu: "auto",
          setJobPrompt: () => {},
          setProjectFilter: () => {},
          setRequestedGpu: () => {},
          visibleWorkers: [
            {
              id: "misregistered-cpu",
              gpuId: "cpu",
              gpuName: "CPU worker",
              status: "idle",
              currentJobId: null,
              capabilities: ["placeholder", "cpu", "video_generate"],
              loadedModels: [],
            },
            {
              id: "python-gpu-0",
              gpuId: "0",
              gpuName: "Fixture GPU 0",
              status: "busy",
              currentJobId: "job-active",
              capabilities: ["placeholder", "gpu", "image_generate"],
              loadedModels: ["z_image_turbo"],
            },
          ],
          },
          <QueueScreen />,
        ),
      );
    });

    expect(container.textContent).toContain("Waiting: an eligible worker is busy.");
    expect(container.textContent).toContain("Blocked: no active worker supports video generate.");
    expect(container.textContent).toContain("Waiting for model download Qwen Image Edit to finish.");
    expect(container.textContent).toContain("Waiting for dependency job-dependency to finish.");
    expect(container.textContent).toContain("Warm: z_image_turbo");
  });

  // Exactly what `with_candle_capabilities` leaves behind when the CUDA probe fails: the bare
  // nvidia descriptor PLUS the `candle` lane marker. The marker is what keeps this worker out of
  // `isPlaceholderOnlyGpuWorker`, so its card still renders.
  const WITHHELD_CAPABILITIES = ["placeholder", "gpu", "nvidia", "candle"];

  it("names the host-side remedy when the GPU worker withheld its capabilities (sc-16260)", async () => {
    // The server/Docker lane's unusable-GPU state, end to end through the UI. The worker is
    // registered and heartbeating, but its startup CUDA probe failed, so it advertises only the
    // bare nvidia descriptor set and reports `unhealthy` with the host-side remedy attached.
    //
    // Before sc-16260 this exact shape rendered as a "Ready" GPU card next to
    // "Blocked: no active worker supports image generate." — both true, neither useful. The
    // remedy has to reach the screen, because on a headless/Docker host there is no setup screen
    // and the operator's only other source is container logs.
    const REMEDY =
      "The NVIDIA kernel driver and the CUDA driver library on this machine are different " +
      "versions, so SceneWorks can't use the GPU. Reboot, then reopen SceneWorks.";
    const RAW_WORKERS = [
      {
        id: "gpu-0",
        gpuId: "0",
        gpuName: "Fixture GPU 0",
        status: "unhealthy",
        statusReason: REMEDY,
        capabilities: WITHHELD_CAPABILITIES,
        loadedModels: [],
      },
    ];
    root = createRoot(container);
    await act(async () => {
      root.render(
        withAppContext(
          {
            activeProject: { id: "project-1", name: "Project 1" },
            createPlaceholderJob: (event) => event.preventDefault(),
            filteredJobs: [
              {
                id: "job-stalled",
                type: "image_generate",
                status: "queued",
                stage: "queued",
                progress: 0,
                projectId: "project-1",
                projectName: "Project 1",
                requestedGpu: "auto",
                payload: { prompt: "mist", model: "z_image_turbo" },
                attempts: 1,
              },
            ],
            gpuOptions: ["auto", "0"],
            jobAction: () => {},
            jobPrompt: "Placeholder generation",
            projectFilter: "all",
            projects: [{ id: "project-1", name: "Project 1" }],
            requestedGpu: "auto",
            setJobPrompt: () => {},
            setProjectFilter: () => {},
            setRequestedGpu: () => {},
            // Piped through App.jsx's OWN `visibleWorkers` filter rather than injected raw.
            // That filter is where this whole feature nearly died: it drops `!isActiveWorker`
            // AND `isPlaceholderOnlyGpuWorker` workers, and an early version of sc-16260 tripped
            // both — so every string asserted below was unreachable in the real app while a
            // hand-injected `visibleWorkers` kept the test green.
            visibleWorkers: RAW_WORKERS.filter(
              (worker) => isActiveWorker(worker) && !isPlaceholderOnlyGpuWorker(worker),
            ),
          },
          <QueueScreen />,
        ),
      );
    });

    // The card must not claim the worker is ready, and must carry the remedy.
    expect(container.textContent).toContain("GPU unavailable");
    expect(container.textContent).not.toContain("Ready");
    expect(container.textContent).toContain(REMEDY);
    // The stalled job explains itself with the same remedy rather than the bare capability miss.
    expect(container.textContent).toContain("this machine's GPU is unavailable");
    expect(container.textContent).not.toContain("Blocked: no active worker supports image generate.");
  });

  it("scopes the unusable-GPU remedy to jobs and GPUs it actually explains (sc-16260)", async () => {
    // A wrong remedy is worse than a vague one, so the branch is scoped twice:
    //   * a queued `model_download` does not need the GPU — blaming the driver would send an
    //     operator off to fix something unrelated to why it is stuck;
    //   * a job pinned to gpu 1 is not explained by gpu 0 being unhealthy.
    root = createRoot(container);
    await act(async () => {
      root.render(
        withAppContext(
          {
            activeProject: { id: "project-1", name: "Project 1" },
            createPlaceholderJob: (event) => event.preventDefault(),
            filteredJobs: [
              {
                id: "job-download",
                type: "model_download",
                status: "queued",
                stage: "queued",
                progress: 0,
                projectId: null,
                projectName: null,
                requestedGpu: "auto",
                payload: { modelId: "sdxl", modelName: "SDXL" },
                attempts: 1,
              },
              {
                id: "job-pinned-elsewhere",
                type: "image_generate",
                status: "queued",
                stage: "queued",
                progress: 0,
                projectId: "project-1",
                projectName: "Project 1",
                requestedGpu: "1",
                payload: { prompt: "mist", model: "z_image_turbo" },
                attempts: 1,
              },
            ],
            gpuOptions: ["auto", "0", "1"],
            jobAction: () => {},
            jobPrompt: "Placeholder generation",
            projectFilter: "all",
            projects: [{ id: "project-1", name: "Project 1" }],
            requestedGpu: "auto",
            setJobPrompt: () => {},
            setProjectFilter: () => {},
            setRequestedGpu: () => {},
            visibleWorkers: [
              {
                id: "gpu-0",
                gpuId: "0",
                gpuName: "Fixture GPU 0",
                status: "unhealthy",
                statusReason: "REMEDY-FOR-GPU-ZERO",
                capabilities: ["placeholder", "gpu", "nvidia"],
                loadedModels: [],
              },
            ],
          },
          <QueueScreen />,
        ),
      );
    });

    // The remedy still renders on gpu 0's own card — it is true of that worker.
    expect(container.textContent).toContain("REMEDY-FOR-GPU-ZERO");
    // But neither queued job may be explained by it.
    expect(container.textContent).toContain("Blocked: no active worker supports model download.");
    expect(container.textContent).toContain("Blocked: no active worker can run image generate on GPU 1.");
    expect(container.textContent).not.toContain("so model download cannot run");
    expect(container.textContent).not.toContain("so image generate cannot run");
  });

  it("does not surface a stale remedy once the worker recovers (sc-16260)", async () => {
    // The recovery direction. `statusReason` is cleared by the store on the first healthy
    // heartbeat, but the UI must not depend on that: a reason left on a non-unhealthy worker is
    // stale by definition and telling an operator to reboot an already-fixed host is worse than
    // saying nothing.
    root = createRoot(container);
    await act(async () => {
      root.render(
        withAppContext(
          {
            activeProject: { id: "project-1", name: "Project 1" },
            createPlaceholderJob: (event) => event.preventDefault(),
            filteredJobs: [],
            gpuOptions: ["auto", "0"],
            jobAction: () => {},
            jobPrompt: "Placeholder generation",
            projectFilter: "all",
            projects: [{ id: "project-1", name: "Project 1" }],
            requestedGpu: "auto",
            setJobPrompt: () => {},
            setProjectFilter: () => {},
            setRequestedGpu: () => {},
            visibleWorkers: [
              {
                id: "gpu-0",
                gpuId: "0",
                gpuName: "Fixture GPU 0",
                status: "idle",
                statusReason: "reboot onto the staged driver",
                capabilities: ["placeholder", "gpu", "image_generate", "candle"],
                loadedModels: [],
              },
            ],
          },
          <QueueScreen />,
        ),
      );
    });

    expect(container.textContent).toContain("Ready");
    expect(container.textContent).not.toContain("reboot onto the staged driver");
    expect(container.textContent).not.toContain("GPU unavailable");
  });

  it("clears completed queue items scoped to the active project filter (issue #1556)", async () => {
    const clearCompletedJobs = vi.fn(() => Promise.resolve());
    const terminalJob = (id, status) => ({
      id,
      type: "image_generate",
      status,
      stage: status,
      progress: 1,
      projectId: "project-1",
      projectName: "Project 1",
      requestedGpu: "auto",
      payload: { prompt: id },
      attempts: 1,
    });
    const baseProps = {
      activeProject: { id: "project-1", name: "Project 1" },
      clearCompletedJobs,
      createPlaceholderJob: (event) => event.preventDefault(),
      gpuOptions: ["auto", "0"],
      jobAction: () => {},
      jobPrompt: "",
      projectFilter: "project-1",
      projects: [{ id: "project-1", name: "Project 1" }],
      requestedGpu: "auto",
      setJobPrompt: () => {},
      setProjectFilter: () => {},
      setRequestedGpu: () => {},
      visibleWorkers: [],
    };
    const findClearButton = () =>
      [...document.body.querySelectorAll("button")].find((button) =>
        button.textContent.startsWith("Clear completed"),
      );

    root = createRoot(container);
    await act(async () => {
      root.render(
        withAppContext(
          {
            ...baseProps,
            // Two terminal jobs (completed + failed) and one still running.
            filteredJobs: [
              terminalJob("job-done", "completed"),
              terminalJob("job-failed", "failed"),
              { ...terminalJob("job-running", "running"), progress: 0.3, stage: "generating" },
            ],
          },
          <QueueScreen />,
        ),
      );
    });

    // The button surfaces the terminal count and is enabled.
    let clearButton = findClearButton();
    expect(clearButton).toBeTruthy();
    expect(clearButton.textContent).toBe("Clear completed (2)");
    expect(clearButton.disabled).toBe(false);

    await act(async () => {
      clearButton.click();
    });
    // Scoped to the active project filter, matching what the operator sees.
    expect(clearCompletedJobs).toHaveBeenCalledWith("project-1");

    // With nothing terminal in view, the action disables and drops the count.
    await act(async () => {
      root.render(
        withAppContext(
          { ...baseProps, filteredJobs: [{ ...terminalJob("job-running", "running"), progress: 0.3, stage: "generating" }] },
          <QueueScreen />,
        ),
      );
    });
    clearButton = findClearButton();
    expect(clearButton.textContent).toBe("Clear completed");
    expect(clearButton.disabled).toBe(true);
  });

  it("cancels all pending queue items scoped to the active project filter (sc-13448)", async () => {
    const cancelPendingJobs = vi.fn(() => Promise.resolve());
    const job = (id, status) => ({
      id,
      type: "image_generate",
      status,
      stage: status,
      progress: status === "running" ? 0.3 : 0,
      projectId: "project-1",
      projectName: "Project 1",
      requestedGpu: "auto",
      payload: { prompt: id },
      attempts: 1,
    });
    const baseProps = {
      activeProject: { id: "project-1", name: "Project 1" },
      cancelPendingJobs,
      createPlaceholderJob: (event) => event.preventDefault(),
      gpuOptions: ["auto", "0"],
      jobAction: () => {},
      jobPrompt: "",
      projectFilter: "project-1",
      projects: [{ id: "project-1", name: "Project 1" }],
      requestedGpu: "auto",
      setJobPrompt: () => {},
      setProjectFilter: () => {},
      setRequestedGpu: () => {},
      visibleWorkers: [],
    };
    const findCancelButton = () =>
      [...document.body.querySelectorAll("button")].find((button) =>
        button.textContent.startsWith("Cancel pending"),
      );

    root = createRoot(container);
    await act(async () => {
      root.render(
        withAppContext(
          {
            ...baseProps,
            // Two pending jobs (queued + pending_caption) and one running (active).
            filteredJobs: [
              job("job-queued", "queued"),
              { ...job("job-caption", "pending_caption"), stage: "pending_caption" },
              { ...job("job-running", "running"), stage: "generating" },
            ],
          },
          <QueueScreen />,
        ),
      );
    });

    // The button surfaces the pending count and is enabled.
    let cancelButton = findCancelButton();
    expect(cancelButton).toBeTruthy();
    expect(cancelButton.textContent).toBe("Cancel pending (2)");
    expect(cancelButton.disabled).toBe(false);

    await act(async () => {
      cancelButton.click();
    });
    // Scoped to the active project filter, matching what the operator sees.
    expect(cancelPendingJobs).toHaveBeenCalledWith("project-1");

    // With nothing pending in view, the action disables and drops the count.
    await act(async () => {
      root.render(
        withAppContext(
          { ...baseProps, filteredJobs: [{ ...job("job-running", "running"), stage: "generating" }] },
          <QueueScreen />,
        ),
      );
    });
    cancelButton = findCancelButton();
    expect(cancelButton.textContent).toBe("Cancel pending");
    expect(cancelButton.disabled).toBe(true);
  });

  it("selects waiting jobs to move to the top and shows the durable queue order", async () => {
    const prioritizeJobs = vi.fn(() => Promise.resolve(true));
    const job = (id, overrides = {}) => ({
      id,
      type: "image_generate",
      status: "queued",
      stage: "queued",
      progress: 0,
      projectId: "project-1",
      projectName: "Project 1",
      requestedGpu: "auto",
      payload: { prompt: id },
      attempts: 1,
      createdAt: "2026-05-19T09:00:00Z",
      ...overrides,
    });
    const running = job("job-running", {
      status: "running",
      stage: "generating",
      progress: 0.4,
      createdAt: "2026-05-19T09:03:00Z",
    });
    const ordinary = job("job-ordinary", { createdAt: "2026-05-19T09:01:00Z" });
    const automatic = job("job-refine", {
      type: "prompt_refine",
      payload: { prompt: "automatic refinement" },
      queueRank: 7,
      createdAt: "2026-05-19T09:02:00Z",
    });

    root = createRoot(container);
    await act(async () => {
      root.render(
        withAppContext(
          {
            activeProject: { id: "project-1", name: "Project 1" },
            createPlaceholderJob: (event) => event.preventDefault(),
            filteredJobs: [ordinary, running, automatic],
            gpuOptions: ["auto", "0"],
            jobAction: () => {},
            prioritizeJobs,
            projectFilter: "all",
            projects: [{ id: "project-1", name: "Project 1" }],
            requestedGpu: "auto",
            setProjectFilter: () => {},
            setRequestedGpu: () => {},
            visibleWorkers: [],
          },
          <QueueScreen />,
        ),
      );
    });

    const titles = [...container.querySelectorAll(".worker-progress-card__title")].map((node) => node.textContent);
    expect(titles[0]).toContain("job-running");
    expect(titles[1]).toContain("automatic refinement");
    expect(titles[2]).toContain("job-ordinary");
    expect(container.querySelectorAll(".queue-priority-badge")).toHaveLength(1);
    expect(container.querySelectorAll('.queue-job-selection input[type="checkbox"]')).toHaveLength(2);

    const moveButton = [...container.querySelectorAll("button")].find((button) => button.textContent.startsWith("Move to top"));
    expect(moveButton.disabled).toBe(true);
    const ordinaryCheckbox = container.querySelector('input[aria-label*="job-ordinary"]');
    await act(async () => {
      ordinaryCheckbox.click();
    });
    expect(moveButton.textContent).toBe("Move to top (1)");
    expect(moveButton.disabled).toBe(false);

    await act(async () => {
      moveButton.click();
    });
    expect(prioritizeJobs).toHaveBeenCalledWith(["job-ordinary"]);
    expect(moveButton.textContent).toBe("Move to top");
    expect(moveButton.disabled).toBe(true);
  });

  it("reveals the full original prompt from a shortened Queue title", async () => {
    const prompt = "A cinematic aerial view of a coastal city at blue hour with ferries crossing a glowing harbor";
    const queuedJob = {
      id: "job-long-prompt",
      type: "video_generate",
      title: "Generate Video — A cinematic aerial view of a coastal city…",
      status: "queued",
      stage: "queued",
      progress: 0,
      projectId: "project-1",
      projectName: "Project 1",
      requestedGpu: "auto",
      payload: { prompt },
      attempts: 1,
      createdAt: "2026-05-19T09:00:00Z",
    };

    root = createRoot(container);
    await act(async () => {
      root.render(
        withAppContext(
          {
            activeProject: { id: "project-1", name: "Project 1" },
            createPlaceholderJob: (event) => event.preventDefault(),
            filteredJobs: [queuedJob],
            gpuOptions: ["auto", "0"],
            jobAction: () => {},
            projectFilter: "all",
            projects: [{ id: "project-1", name: "Project 1" }],
            requestedGpu: "auto",
            setProjectFilter: () => {},
            setRequestedGpu: () => {},
            visibleWorkers: [],
          },
          <QueueScreen />,
        ),
      );
    });

    const title = container.querySelector(".worker-progress-card__title");
    const toggle = container.querySelector(".worker-progress-card__title-toggle");
    expect(title.textContent).toBe(queuedJob.title);
    expect(toggle.textContent).toBe("Show full prompt");

    await act(async () => toggle.click());
    expect(title.textContent).toBe(`Generate Video — ${prompt}`);
    expect(toggle.textContent).toBe("Show less");
  });

  it("dismisses an individual completed queue item via the per-card × (issue #1556)", async () => {
    const clearJob = vi.fn(() => Promise.resolve());
    const completedJob = {
      id: "job-done",
      type: "image_generate",
      status: "completed",
      stage: "completed",
      progress: 1,
      projectId: "project-1",
      projectName: "Project 1",
      requestedGpu: "auto",
      payload: { prompt: "a fox" },
      attempts: 1,
    };
    const runningJob = {
      ...completedJob,
      id: "job-running",
      status: "running",
      stage: "generating",
      progress: 0.3,
    };

    root = createRoot(container);
    await act(async () => {
      root.render(
        withAppContext(
          {
            activeProject: { id: "project-1", name: "Project 1" },
            clearJob,
            createPlaceholderJob: (event) => event.preventDefault(),
            filteredJobs: [completedJob, runningJob],
            gpuOptions: ["auto", "0"],
            jobAction: () => {},
            jobPrompt: "",
            projectFilter: "all",
            projects: [{ id: "project-1", name: "Project 1" }],
            requestedGpu: "auto",
            setJobPrompt: () => {},
            setProjectFilter: () => {},
            setRequestedGpu: () => {},
            visibleWorkers: [],
          },
          <QueueScreen />,
        ),
      );
    });

    // Exactly one × renders — on the completed card, not the running one.
    const dismissButtons = [...document.body.querySelectorAll(".worker-progress-card__dismiss")];
    expect(dismissButtons.length).toBe(1);

    await act(async () => {
      dismissButtons[0].click();
    });
    expect(clearJob).toHaveBeenCalledWith(completedJob);
  });

  it("updates Queue GPU utilization when worker props change", async () => {
    const queueProps = {
      activeProject: { id: "project-1", name: "Project 1" },
      createPlaceholderJob: (event) => event.preventDefault(),
      filteredJobs: [],
      gpuOptions: ["auto", "0"],
      jobAction: () => {},
      jobPrompt: "Placeholder generation",
      projectFilter: "all",
      projects: [{ id: "project-1", name: "Project 1" }],
      requestedGpu: "auto",
      setJobPrompt: () => {},
      setProjectFilter: () => {},
      setRequestedGpu: () => {},
    };
    const worker = {
      id: "python-gpu-0",
      gpuId: "0",
      gpuName: "Fixture GPU 0",
      status: "idle",
      capabilities: ["placeholder", "gpu", "image_generate"],
      loadedModels: [],
      utilization: { memoryTotalMb: 24576, memoryUsedMb: 4096, memoryFreeMb: 20480, gpuLoadPercent: 12 },
    };

    root = createRoot(container);
    await act(async () => {
      root.render(withAppContext({ ...queueProps, visibleWorkers: [worker] }, <QueueScreen />));
    });

    expect(container.textContent).toContain("20.0 GiB");
    expect(container.textContent).toContain("12%");

    await act(async () => {
      root.render(
        withAppContext(
          {
            ...queueProps,
            visibleWorkers: [
              {
                ...worker,
                utilization: { memoryTotalMb: 24576, memoryUsedMb: 12288, memoryFreeMb: 12288, gpuLoadPercent: 67 },
              },
            ],
          },
          <QueueScreen />,
        ),
      );
    });

    expect(container.textContent).toContain("12.0 GiB / 24.0 GiB");
    expect(container.textContent).toContain("67%");
    expect(container.textContent).not.toContain("20.0 GiB");
  });

  it("keeps one training continuation action and preserves its form across Queue refreshes", async () => {
    root = createRoot(container);
    const job = {
      id: "completed-training", type: "lora_train", status: "completed", attempts: 1,
      payload: { dryRun: false, plan: { target: { outputKind: "lora" }, config: { steps: 500 } } },
      result: { stepsCompleted: 500 },
    };
    const jobAction = vi.fn(async () => true);
    const refresh = async (tick) => act(async () => root.render(withAppContext({
      filteredJobs: [{ ...job, updatedAt: `2026-12-06T12:00:${String(tick).padStart(2, "0")}Z` }],
      gpuOptions: ["auto"], projects: [], requestedGpu: "auto", projectFilter: "all",
      visibleWorkers: [], jobAction,
    }, <QueueScreen />)));
    const actionButtons = () => [...container.querySelectorAll(".worker-progress-card__actions button")];

    for (let tick = 0; tick < 5; tick += 1) {
      await refresh(tick);
      expect(container.querySelectorAll(".worker-progress-card")).toHaveLength(1);
      expect(actionButtons().map((button) => button.textContent))
        .toEqual(["Continue training", "Restart from step 0", "Duplicate"]);
    }

    await act(async () => actionButtons()[0].click());
    await act(waitForLazyScreenImports);
    const form = container.querySelector('[aria-label="Continue training"]');
    const input = form.querySelector("input");
    act(() => {
      Object.getOwnPropertyDescriptor(window.HTMLInputElement.prototype, "value").set.call(input, "250");
      input.dispatchEvent(new Event("input", { bubbles: true }));
    });
    for (let tick = 5; tick < 10; tick += 1) {
      await refresh(tick);
      expect(container.querySelectorAll(".training-continue-form")).toHaveLength(1);
      expect(container.querySelector(".training-continue-form")).toBe(form);
      expect(input.value).toBe("250");
      expect(actionButtons().map((button) => button.textContent))
        .toEqual(["Start continued run", "Cancel", "Restart from step 0", "Duplicate"]);
    }

    await act(async () => form.dispatchEvent(new Event("submit", { bubbles: true, cancelable: true })));
    expect(jobAction).toHaveBeenCalledExactlyOnceWith(
      expect.objectContaining({ id: job.id, updatedAt: "2026-12-06T12:00:09Z" }),
      "continue-training", { body: { additionalSteps: 250 } },
    );
    expect(actionButtons().map((button) => button.textContent))
      .toEqual(["Continue training", "Restart from step 0", "Duplicate"]);
  });

  it("keeps replay actions and refusals inside their job cards and gates unsupported history", async () => {
    root = createRoot(container);
    const supported = { id: "can-replay", type: "image_generate", status: "completed", payload: {}, exactReplay: { supported: true } };
    const unsupported = { ...supported, id: "cannot-replay", exactReplay: { supported: false, reason: "execution_unavailable" } };
    const jobAction = vi.fn(async () => ({ code: "replay_unavailable", context: { reason: "device_unavailable" } }));
    await act(async () => root.render(withAppContext({
      filteredJobs: [supported, unsupported], gpuOptions: ["auto"], projects: [],
      requestedGpu: "auto", projectFilter: "all", visibleWorkers: [], jobAction,
    }, <QueueScreen />)));
    const cards = [...container.querySelectorAll(".worker-progress-card")];
    expect(cards).toHaveLength(2);
    const [replay, disabledReplay] = cards.map((card) => [...card.querySelectorAll("button")].find((button) => button.textContent === "Exact replay"));
    expect(replay.closest(".worker-progress-card__actions")).not.toBeNull();
    expect(replay.disabled).toBe(false);
    expect(disabledReplay.disabled).toBe(true);
    expect(disabledReplay.title).toContain("Use Duplicate to generate again.");
    await act(async () => replay.click());
    expect(jobAction).toHaveBeenCalledWith(supported, "exact-replay");
    expect(cards[0].querySelector('[role="alert"]').textContent).toBe("The original worker is unavailable.");
    expect(cards[1].querySelector('[role="alert"]')).toBeNull();
  });
});
