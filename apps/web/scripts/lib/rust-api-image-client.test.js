// SW-7481 — the shared rust-api image client reports what the API said when a job is refused, fails
// or runs out of time. A local stub HTTP server stands in for the API; nothing renders.
import { createServer } from "node:http";

import { afterEach, describe, expect, it } from "vitest";

import { describeJob, renderImage } from "./rust-api-image-client.mjs";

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
      /job job-2 timed out after 0s; last snapshot: .*waiting for an MLX worker/,
    );
  });
});
