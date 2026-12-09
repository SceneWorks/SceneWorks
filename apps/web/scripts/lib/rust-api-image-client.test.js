// SW-7481 — the shared rust-api image client reports what the API said when a job is refused, fails
// or runs out of time. A local stub HTTP server stands in for the API; nothing renders.
import { createServer } from "node:http";

import { afterEach, describe, expect, it } from "vitest";

import { awaitResultAsset, describeJob, jobProgressLine, jobSignature, pollJob, renderImage } from "./rust-api-image-client.mjs";

let server = null;

async function stubApi(handler) {
  server = createServer(handler);
  await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
  return `http://127.0.0.1:${server.address().port}`;
}

afterEach(async () => {
  if (server) {
    server.closeAllConnections();
    await new Promise((resolve) => server.close(resolve));
  }
  server = null;
});

const json = (res, status, body) => {
  res.writeHead(status, { "content-type": "application/json" });
  res.end(JSON.stringify(body));
};

describe("rust-api image client failure reports", () => {
  it("bounds a job snapshot for an error message", () => {
    expect(describeJob({ status: "queued" })).toBe('{"status":"queued"}');
    const long = describeJob({ message: "x".repeat(5000) });
    expect(long.length).toBeLessThan(2100);
    expect(long).toMatch(/… \(\d+ chars\)$/);
    const brief = JSON.parse(
      describeJob({
        id: "j",
        status: "queued",
        workerId: null,
        message: "waiting",
        payload: { model: "z_image_turbo", width: 1024, modelManifestEntry: { huge: "x".repeat(40_000) } },
      }),
    );
    expect(brief).toEqual({ id: "j", status: "queued", workerId: null, message: "waiting", payload: { model: "z_image_turbo", width: 1024 } });
  });

  it("puts the API's refusal body in the error", async () => {
    const base = await stubApi((req, res) =>
      json(res, 409, { detail: "z_image_turbo is not installed on this host", code: "model_not_installed" }),
    );
    await expect(renderImage(base, { prompt: "p" })).rejects.toThrow(/HTTP 409: .*model_not_installed/);
  });

  it("puts a failed job's whole snapshot in the error", async () => {
    const base = await stubApi((req, res) =>
      req.method === "POST"
        ? json(res, 201, { id: "job-1" })
        : json(res, 200, { id: "job-1", status: "failed", error: "worker refused", workerId: "w-mlx" }),
    );
    await expect(renderImage(base, { prompt: "p" })).rejects.toThrow(
      /job failed: worker refused; snapshot: .*"workerId":"w-mlx"/,
    );
  });

  it("stops a job at the caller's time limit and shows its last snapshot", async () => {
    const base = await stubApi((req, res) =>
      req.method === "POST"
        ? json(res, 201, { id: "job-2" })
        : json(res, 200, { id: "job-2", status: "queued", message: "waiting for an MLX worker" }),
    );
    await expect(renderImage(base, { prompt: "p" }, { timeoutMs: 1 })).rejects.toThrow(
      /job job-2 timed out after 0s \(cancel requested\); last snapshot: .*waiting for an MLX worker/,
    );
  });
});

describe("pollJob progress and stall detection", () => {
  it("a job moves when its status, progress, stage, message or worker changes, not its timestamps", () => {
    const a = { status: "running", progress: 0.2, stage: "load", message: "m", workerId: "w", updatedAt: "1" };
    expect(jobSignature({ ...a, updatedAt: "2", lastHeartbeatAt: "3" })).toBe(jobSignature(a));
    for (const change of [{ status: "queued" }, { progress: 0.3 }, { stage: "denoise" }, { message: "n" }, { workerId: "x" }]) {
      expect(jobSignature({ ...a, ...change })).not.toBe(jobSignature(a));
    }
    expect(jobProgressLine(a)).toBe('running 0.2 stage=load "m"');
  });

  it("reports progress on schedule, and fails a job that stops moving and asks the API to cancel it", async () => {
    const calls = [];
    const base = await stubApi((req, res) => {
      calls.push(`${req.method} ${req.url}`);
      json(res, 200, { id: "job-3", status: "running", progress: 0.1, message: "verifying model files" });
    });
    let clock = 0;
    const lines = [];
    await expect(
      pollJob(base, "job-3", {
        intervalMs: 0,
        timeoutMs: 10_000,
        stallMs: 3_000,
        progressEveryMs: 2_000,
        onProgress: (snap, elapsed) => lines.push(`${elapsed} ${jobProgressLine(snap)}`),
        now: () => (clock += 1_000),
      }),
    ).rejects.toThrow(/job job-3 stalled: no change .* for 3s \(cancel requested\); last snapshot: .*verifying model files/);
    expect(lines[0]).toBe('2000 running 0.1 "verifying model files"');
    expect(calls).toContain("POST /api/v1/jobs/job-3/cancel");
  });

  it("does not call a moving job stalled", async () => {
    let polls = 0;
    const base = await stubApi((req, res) => {
      polls += 1;
      json(res, 200, polls < 6 ? { id: "job-4", status: "running", progress: polls / 10 } : { id: "job-4", status: "completed" });
    });
    let clock = 0;
    const done = await pollJob(base, "job-4", { intervalMs: 0, stallMs: 1_500, now: () => (clock += 1_000) });
    expect(done.status).toBe("completed");
  });
});

describe("a completed job whose result does not name its asset yet", () => {
  const completed = (assets) => ({ id: "job-5", status: "completed", result: assets ? { assets } : {} });
  const asset = [{ file: { path: "assets/images/gs/img_0.png" } }];

  it("is read again until its asset appears, and the asset is then downloaded", async () => {
    let jobReads = 0;
    const calls = [];
    const base = await stubApi((req, res) => {
      calls.push(`${req.method} ${req.url}`);
      if (req.method === "POST") return json(res, 201, { id: "job-5" });
      if (req.url.startsWith("/api/v1/jobs/")) {
        jobReads += 1;
        return json(res, 200, completed(jobReads >= 3 ? asset : null));
      }
      res.writeHead(200, { "content-type": "image/png" });
      return res.end(Buffer.from([1, 2, 3]));
    });
    const { png, job } = await renderImage(base, { prompt: "p", projectId: "proj" });
    expect(job.result.assets).toEqual(asset);
    expect([...png]).toEqual([1, 2, 3]);
    expect(jobReads).toBe(3);
    expect(calls.at(-1)).toBe("GET /api/v1/projects/proj/files/assets/images/gs/img_0.png");
  });

  it("fails with its snapshot once the wait is over", async () => {
    let clock = 0;
    let reads = 0;
    const base = await stubApi((req, res) => {
      reads += 1;
      json(res, 200, completed(null));
    });
    await expect(
      awaitResultAsset(base, "job-5", completed(null), { waitMs: 3_000, intervalMs: 0, now: () => (clock += 1_000) }),
    ).rejects.toThrow(/completed job had no result asset file path after 3s; snapshot: .*"status":"completed"/);
    expect(reads).toBe(2);
  });
});
