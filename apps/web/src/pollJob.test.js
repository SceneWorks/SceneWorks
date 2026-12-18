import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { apiFetch } from "./api.js";
import { abortableDelay, pollJobToCompletion } from "./pollJob.js";
import { registerJobProgressFeed } from "./jobProgressEvents.js";

vi.mock("./api.js", () => ({
  apiFetch: vi.fn(),
}));

// pollJobToCompletion (sc-8856) is the shared POST-then-poll-until-terminal runner behind the
// five App.jsx callbacks (refinePrompt / magicPrompt / imageCaption / imageDescribe /
// compareFaceLikeness). These tests pin the mechanism that was previously copy-pasted five times:
// it POSTs the create endpoint, polls GET /jobs/:id on a 1s cadence, and honours each caller's own
// resolve/terminal/timeout semantics. Fake timers advance the inter-poll abortableDelay(1000).

// Drive apiFetch as: first call (the POST) returns `created`; every subsequent call (a GET
// /jobs/:id poll) returns the next status object from `pollResponses` (last one repeats).
function stubApi({ created, pollResponses }) {
  let pollIdx = 0;
  apiFetch.mockImplementation(async (path, _token, options) => {
    if (options?.method === "POST") {
      return created;
    }
    const idx = Math.min(pollIdx, pollResponses.length - 1);
    pollIdx += 1;
    return pollResponses[idx];
  });
}

// Await a promise while flushing the fake-timer queue, so the internal abortableDelay(1000) waits
// resolve and the poll loop advances without real wall-clock time.
async function runWithTimers(promise) {
  const settled = promise.then(
    (value) => ({ ok: true, value }),
    (error) => ({ ok: false, error }),
  );
  // Advance well past several 1s poll intervals; the loop settles as soon as a terminal status
  // (or the deadline) is reached.
  for (let i = 0; i < 200; i += 1) {
    await vi.advanceTimersByTimeAsync(1000);
  }
  return settled;
}

const baseArgs = {
  createPath: "/api/v1/prompts/refine",
  body: { prompt: "dog" },
  deadlineMs: 120000,
  resolveResult: (job) => {
    const refined = job.result?.refinedPrompt;
    if (!refined) {
      throw new Error("Refinement returned an empty prompt.");
    }
    return refined;
  },
  token: "tok",
  startError: "Could not start prompt refinement.",
  failureError: "Prompt refinement failed.",
  timeoutError: "Prompt refinement timed out. Is the refinement runtime running?",
};

describe("pollJobToCompletion (sc-8856)", () => {
  beforeEach(() => {
    vi.useFakeTimers();
    apiFetch.mockReset();
  });

  afterEach(() => {
    vi.useRealTimers();
  });

  it("POSTs the create endpoint with the stringified body and the token", async () => {
    stubApi({
      created: { id: "job-1" },
      pollResponses: [{ status: "completed", result: { refinedPrompt: "rewritten" } }],
    });

    const settled = await runWithTimers(pollJobToCompletion({ ...baseArgs }));

    expect(settled).toEqual({ ok: true, value: "rewritten" });
    const postCall = apiFetch.mock.calls.find(([, , opts]) => opts?.method === "POST");
    expect(postCall[0]).toBe("/api/v1/prompts/refine");
    expect(postCall[1]).toBe("tok");
    expect(postCall[2].body).toBe(JSON.stringify({ prompt: "dog" }));
  });

  it("polls GET /jobs/:id until completed and returns the caller's resolved result", async () => {
    stubApi({
      created: { id: "job-9" },
      pollResponses: [
        { status: "queued" },
        { status: "running" },
        { status: "completed", result: { refinedPrompt: "final prompt" } },
      ],
    });

    const settled = await runWithTimers(pollJobToCompletion({ ...baseArgs }));

    expect(settled).toEqual({ ok: true, value: "final prompt" });
    const getCalls = apiFetch.mock.calls.filter(([, , opts]) => opts?.method !== "POST");
    expect(getCalls.every(([path]) => path === "/api/v1/jobs/job-9")).toBe(true);
    // queued + running + completed = three polls.
    expect(getCalls.length).toBe(3);
  });

  it("completes immediately from the existing authenticated job stream without polling", async () => {
    const feed = registerJobProgressFeed("tok", () => null);
    const unrelatedFeed = registerJobProgressFeed("other-token", () => null);
    feed.setConnected(true);
    unrelatedFeed.setConnected(true);
    stubApi({ created: { id: "job-live", status: "queued", revision: 1 }, pollResponses: [] });
    try {
      const completed = pollJobToCompletion({ ...baseArgs });
      await vi.advanceTimersByTimeAsync(3000);
      unrelatedFeed.publish({ id: "job-live", status: "completed", revision: 9, result: { refinedPrompt: "wrong host token" } });
      feed.publish({ id: "different-job", status: "completed", revision: 9 });
      feed.publish({ id: "job-live", status: "running", revision: 3, progress: 0.5 });
      feed.publish({ id: "job-live", status: "completed", revision: 2, result: { refinedPrompt: "stale" } });
      await vi.advanceTimersByTimeAsync(3000);
      expect(apiFetch).toHaveBeenCalledTimes(1);
      feed.publish({ id: "job-live", status: "completed", revision: 4, result: { refinedPrompt: "stream result" } });
      await expect(completed).resolves.toBe("stream result");
      expect(apiFetch).toHaveBeenCalledTimes(1);
    } finally {
      feed.close();
      unrelatedFeed.close();
    }
  });

  it("observes completion already delivered before the creation response", async () => {
    const feed = registerJobProgressFeed("tok", (id) => ({ id, status: "completed", revision: 2, result: { refinedPrompt: "early" } }));
    feed.setConnected(true);
    stubApi({ created: { id: "job-early", status: "queued", revision: 1 }, pollResponses: [] });
    try {
      await expect(pollJobToCompletion({ ...baseArgs })).resolves.toBe("early");
      expect(apiFetch).toHaveBeenCalledTimes(1);
    } finally {
      feed.close();
    }
  });

  it.each(["quiet", "disconnected"])("falls back to GET when the stream is %s", async (mode) => {
    const feed = registerJobProgressFeed("tok", () => null);
    feed.setConnected(true);
    stubApi({ created: { id: "job-missed", status: "queued" }, pollResponses: [{ status: "completed", result: { refinedPrompt: "fallback" } }] });
    try {
      const completed = pollJobToCompletion({ ...baseArgs });
      await vi.advanceTimersByTimeAsync(3000);
      expect(apiFetch).toHaveBeenCalledTimes(1);
      if (mode === "disconnected") {
        feed.setConnected(false);
        await vi.advanceTimersByTimeAsync(0);
      } else {
        await vi.advanceTimersByTimeAsync(7000);
      }
      await expect(completed).resolves.toBe("fallback");
      expect(apiFetch.mock.calls.filter(([path]) => path.endsWith("/job-missed"))).toHaveLength(1);
    } finally {
      feed.close();
    }
  });

  it("keeps a terminal event that arrives while a fallback request is in flight", async () => {
    const feed = registerJobProgressFeed("tok", () => null);
    feed.setConnected(true);
    let pollSignal;
    apiFetch.mockImplementation((_path, _token, options) => options?.method === "POST"
      ? Promise.resolve({ id: "job-race", status: "queued", revision: 1 })
      : new Promise(() => { pollSignal = options.signal; }));
    try {
      const completed = pollJobToCompletion({ ...baseArgs });
      await vi.advanceTimersByTimeAsync(10_000);
      feed.publish({ id: "job-race", status: "completed", revision: 3, result: { refinedPrompt: "new" } });
      await expect(completed).resolves.toBe("new");
      expect(pollSignal.aborted).toBe(true);
    } finally {
      feed.close();
    }
  });

  it("accepts REST completion with a higher revision after an API clock correction", async () => {
    const feed = registerJobProgressFeed("tok", () => null);
    feed.setConnected(true);
    stubApi({
      created: { id: "job-clock", status: "queued", revision: 1, updatedAt: "2026-12-18T00:02:00Z" },
      pollResponses: [{ id: "job-clock", status: "completed", revision: 3, updatedAt: "2026-12-18T00:01:00Z", result: { refinedPrompt: "done" } }],
    });
    try {
      const completed = pollJobToCompletion({ ...baseArgs });
      await vi.advanceTimersByTimeAsync(0);
      feed.publish({ id: "job-clock", status: "running", revision: 2, updatedAt: "2026-12-18T00:03:00Z" });
      await vi.advanceTimersByTimeAsync(10_000);
      await expect(completed).resolves.toBe("done");
    } finally {
      feed.close();
    }
  });

  it("throws the caller's startError when the POST returns no job id", async () => {
    stubApi({ created: {}, pollResponses: [] });

    const settled = await runWithTimers(pollJobToCompletion({ ...baseArgs }));

    expect(settled.ok).toBe(false);
    expect(settled.error.message).toBe("Could not start prompt refinement.");
  });

  it("lets the caller's resolveResult throw on an empty completed result", async () => {
    stubApi({
      created: { id: "job-2" },
      pollResponses: [{ status: "completed", result: {} }],
    });

    const settled = await runWithTimers(pollJobToCompletion({ ...baseArgs }));

    expect(settled.ok).toBe(false);
    expect(settled.error.message).toBe("Refinement returned an empty prompt.");
  });

  it.each(["failed", "canceled", "interrupted"])(
    "throws the failureError on a %s terminal status",
    async (status) => {
      stubApi({ created: { id: "job-3" }, pollResponses: [{ status }] });

      const settled = await runWithTimers(pollJobToCompletion({ ...baseArgs }));

      expect(settled.ok).toBe(false);
      expect(settled.error.message).toBe("Prompt refinement failed.");
    },
  );

  it("prefers the job's own message/error over the generic failureError", async () => {
    stubApi({
      created: { id: "job-4" },
      pollResponses: [{ status: "failed", message: "runtime exploded" }],
    });

    const settled = await runWithTimers(pollJobToCompletion({ ...baseArgs }));

    expect(settled.ok).toBe(false);
    expect(settled.error.message).toBe("runtime exploded");
  });

  // The worker marks a failed job with a generic status message ("Prompt refinement failed.") and
  // records the reason in `error`; the reason is what the user needs to see.
  it("shows the job's error ahead of its generic status message", async () => {
    stubApi({
      created: { id: "job-4b" },
      pollResponses: [
        {
          status: "failed",
          message: "Prompt refinement failed.",
          error: "The MiniMax-H3-Image prompt expander returned output this build cannot read.",
        },
      ],
    });

    const settled = await runWithTimers(pollJobToCompletion({ ...baseArgs }));

    expect(settled.ok).toBe(false);
    expect(settled.error.message).toBe(
      "The MiniMax-H3-Image prompt expander returned output this build cannot read.",
    );
  });

  it("throws the timeoutError once the deadline passes with no terminal status", async () => {
    // deadlineMs 3s => the loop gets ~2 polls before Date.now() crosses the deadline.
    stubApi({ created: { id: "job-5" }, pollResponses: [{ status: "running" }] });

    const settled = await runWithTimers(
      pollJobToCompletion({ ...baseArgs, deadlineMs: 3000 }),
    );

    expect(settled.ok).toBe(false);
    expect(settled.error.message).toBe(
      "Prompt refinement timed out. Is the refinement runtime running?",
    );
  });

  // A Qwen3.8 27B "Prompt from image" works for minutes; it must outlive a fixed deadline for as
  // long as it reports progress.
  it("restarts the deadline while the job reports progress", async () => {
    const working = Array.from({ length: 20 }, (_, step) => ({
      status: "running", stage: "running", message: "Describing image.", progress: 0.4 + step / 100,
    }));
    stubApi({
      created: { id: "job-long" },
      pollResponses: [...working, { status: "completed", result: { refinedPrompt: "a scene" } }],
    });

    const settled = await runWithTimers(
      pollJobToCompletion({
        ...baseArgs, deadlineMs: 5000, cancelOnExit: true, restartDeadlineOnProgress: true,
      }),
    );

    expect(settled).toEqual({ ok: true, value: "a scene" });
    expect(apiFetch.mock.calls.filter(([path]) => path.endsWith("/cancel"))).toEqual([]);
  });

  it("times out and cancels the job when only its heartbeat moves", async () => {
    let beat = 0;
    apiFetch.mockImplementation(async (_path, _token, options) =>
      options?.method === "POST"
        ? { id: "job-stuck" }
        : { status: "running", stage: "running", message: "Describing image.", progress: 0.4,
            lastHeartbeatAt: String((beat += 1)), updatedAt: String(beat) },
    );

    const settled = await runWithTimers(
      pollJobToCompletion({
        ...baseArgs, deadlineMs: 5000, cancelOnExit: true, restartDeadlineOnProgress: true,
      }),
    );

    expect(settled.ok).toBe(false);
    expect(settled.error.message).toBe(baseArgs.timeoutError);
    expect(
      apiFetch.mock.calls.filter(([path]) => path === "/api/v1/jobs/job-stuck/cancel"),
    ).toHaveLength(1);
  });

  it("aborts the inter-poll delay when the signal fires", async () => {
    stubApi({ created: { id: "job-6" }, pollResponses: [{ status: "running" }] });
    const controller = new AbortController();

    const promise = pollJobToCompletion({ ...baseArgs, signal: controller.signal });
    const settled = promise.then(
      (value) => ({ ok: true, value }),
      (error) => ({ ok: false, error }),
    );
    controller.abort();
    await vi.advanceTimersByTimeAsync(1000);

    const result = await settled;
    expect(result.ok).toBe(false);
    expect(result.error.name).toBe("AbortError");
  });

  it("rejects immediately when the signal is already aborted", async () => {
    stubApi({ created: { id: "job-7" }, pollResponses: [{ status: "running" }] });
    const controller = new AbortController();
    controller.abort();

    const settled = await runWithTimers(
      pollJobToCompletion({ ...baseArgs, signal: controller.signal }),
    );

    expect(settled.ok).toBe(false);
    expect(settled.error.name).toBe("AbortError");
  });
});

describe("abortableDelay listener lifecycle", () => {
  beforeEach(() => {
    vi.useFakeTimers();
  });

  afterEach(() => {
    vi.useRealTimers();
  });

  it("removes its abort listener when the timer resolves", async () => {
    const controller = new AbortController();
    const add = vi.spyOn(controller.signal, "addEventListener");
    const remove = vi.spyOn(controller.signal, "removeEventListener");

    const promise = abortableDelay(25, controller.signal);
    await vi.advanceTimersByTimeAsync(25);
    await promise;

    expect(add).toHaveBeenCalledWith("abort", expect.any(Function), { once: true });
    const handler = add.mock.calls[0][1];
    expect(remove).toHaveBeenCalledWith("abort", handler);
  });

  it("removes its abort listener when abort rejects the delay", async () => {
    const controller = new AbortController();
    const add = vi.spyOn(controller.signal, "addEventListener");
    const remove = vi.spyOn(controller.signal, "removeEventListener");
    const promise = abortableDelay(25, controller.signal);
    const rejected = promise.catch((error) => error);

    controller.abort();

    expect((await rejected).name).toBe("AbortError");
    const handler = add.mock.calls[0][1];
    expect(remove).toHaveBeenCalledWith("abort", handler);
  });
});
