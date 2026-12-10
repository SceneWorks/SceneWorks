// Shared rust-api client for the batch preview generators (sc-13135 style thumbnails, SW-7481
// Prompt Builder tiles). Both scripts drive the same local API the same way: resolve the base URL,
// create a scratch project, submit one fixed-seed image job, poll it to a terminal state and
// download the PNG. The pure pieces (base-URL resolution, payload shape, skip rule) are unit-tested
// through both scripts' tests; the network pieces need a running rust-api and are never exercised
// in tests.
import { existsSync } from "node:fs";

// Base-URL composition defaults. These mirror the env vars rust-api itself reads
// (apps/rust-api/src/server.rs): SCENEWORKS_API_HOST / SCENEWORKS_API_PORT.
export const DEFAULT_HOST = "127.0.0.1";
export const DEFAULT_PORT = 8000;

/**
 * Validate a port value (from --port or SCENEWORKS_API_PORT) as a positive integer, throwing a
 * clear error otherwise. `source` names the origin so the message points at the right knob.
 */
export function parsePort(raw, source) {
  const str = String(raw).trim();
  const n = Number.parseInt(str, 10);
  if (!/^\d+$/.test(str) || !Number.isInteger(n) || n <= 0) {
    throw new Error(`${source} expects a positive integer port, got "${raw}"`);
  }
  return n;
}

/**
 * Resolve the rust-api base URL from parsed flags + env. Order (exact):
 *   1. `base` (from --base) → used verbatim (trailing slash already trimmed).
 *   2. else `http://{host}:{port}` with host = --host | SCENEWORKS_API_HOST | 127.0.0.1
 *      and port = --port | SCENEWORKS_API_PORT | 8000.
 * env is injected (not read from process.env directly) so callers/tests stay pure.
 */
export function resolveBaseUrl({ base, host, port } = {}, env = {}) {
  if (base != null) {
    return String(base).replace(/\/+$/, "");
  }
  const h = host ?? env.SCENEWORKS_API_HOST ?? DEFAULT_HOST;
  const rawPort = port ?? env.SCENEWORKS_API_PORT ?? DEFAULT_PORT;
  const p = parsePort(rawPort, port != null ? "--port" : "SCENEWORKS_API_PORT");
  return `http://${h}:${p}`;
}

/**
 * Build the JSON body for POST /api/v1/image/jobs. camelCase; `count: 1` is REQUIRED (the API's
 * blanket default is 4). width == height == size. A fixed seed keeps the noise identical across
 * every render so the prompt is the only variable.
 */
export function buildJobPayload({ prompt, model, seed, size, projectId, count = 1 }) {
  return {
    projectId,
    prompt,
    model,
    count,
    width: size,
    height: size,
    seed,
    // The prompt is composed CLIENT-SIDE, so we must NOT also send a `styleId`: the rust-api
    // (sc-13134) folds styleId server-side whenever presetPromptResolvedClientSide is falsy, which
    // would run compose_styled_prompt AGAIN over an already-composed prompt and DOUBLE the style.
    // `styleId` is a recognized DTO field — it is NOT ignored. So we omit it and set the flag,
    // exactly like apps/web/src/imageJobRequest.js does. (sc-13135)
    presetPromptResolvedClientSide: true,
  };
}

/** Resumability rule: skip when the output already exists and --force was not passed. */
export function shouldSkip(path, force, exists = existsSync) {
  return !force && exists(path);
}

const TERMINAL = new Set(["completed", "failed", "canceled", "interrupted"]);
export const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

export async function assertApiReachable(base) {
  try {
    const res = await fetch(`${base}/api/v1/projects`, { method: "GET" });
    if (!res.ok) {
      throw new Error(`GET /api/v1/projects → HTTP ${res.status}`);
    }
  } catch (err) {
    throw new Error(
      `rust-api not reachable at ${base} (${err.message}). Start it (SCENEWORKS_API_PORT ` +
        `defaults to 8000) or pass --base, or use --dry-run to inspect payloads offline.`,
    );
  }
}

/** Create a project named `<label> <utc stamp>` and return its id. */
export async function createScratchProject(base, label) {
  const name = `${label} ${new Date().toISOString().slice(0, 19).replace(/[:T]/g, "-")}`;
  const res = await fetch(`${base}/api/v1/projects`, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ name }),
  });
  if (res.status !== 201) {
    throw new Error(`POST /api/v1/projects → HTTP ${res.status}: ${await res.text()}`);
  }
  const summary = await res.json();
  return summary.id;
}

export async function submitJob(base, payload) {
  const res = await fetch(`${base}/api/v1/image/jobs`, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (res.status !== 201) {
    throw new Error(`submit → HTTP ${res.status}: ${(await res.text()).slice(0, 2000)}`);
  }
  const snap = await res.json();
  if (!snap?.id) {
    throw new Error("submit response missing job id");
  }
  return snap.id;
}

/**
 * A job snapshot for an error message, bounded. The payload is reduced to the request's own fields:
 * its embedded model manifest entry runs to tens of KB and pushed status, worker and message out
 * of the bound in run 48348776406.
 */
export function describeJob(snap) {
  const payload = snap?.payload;
  const brief =
    payload && typeof payload === "object"
      ? {
          ...snap,
          payload: Object.fromEntries(
            ["model", "mode", "width", "height", "count", "seed", "tier", "quantization", "advanced"]
              .filter((key) => key in payload)
              .map((key) => [key, payload[key]]),
          ),
        }
      : (snap ?? null);
  const text = JSON.stringify(brief);
  return text.length > 2000 ? `${text.slice(0, 2000)}… (${text.length} chars)` : text;
}

/** What counts as a job moving: its status, progress, stage, message or worker changing. */
export function jobSignature(snap) {
  return JSON.stringify([snap?.status, snap?.progress, snap?.stage, snap?.message, snap?.workerId]);
}

/** One progress line for a job snapshot. */
export function jobProgressLine(snap) {
  const pct = typeof snap?.progress === "number" ? ` ${Math.round(snap.progress * 100) / 100}` : "";
  const stage = snap?.stage ? ` stage=${typeof snap.stage === "string" ? snap.stage : JSON.stringify(snap.stage)}` : "";
  return `${snap?.status ?? "unknown"}${pct}${stage}${snap?.message ? ` "${snap.message}"` : ""}`;
}

/** Ask the API to cancel a job through the engine's own cancel path. Never throws. */
export async function cancelJob(base, jobId) {
  try {
    const res = await fetch(`${base}/api/v1/jobs/${jobId}/cancel`, { method: "POST" });
    return res.ok;
  } catch {
    return false;
  }
}

/**
 * Poll a job to a terminal state. It fails, after asking the API to cancel the job, when it has
 * run `timeoutMs` in all or its status, progress, stage, message and worker have not changed for
 * `stallMs`. `onProgress(snap, elapsedMs)` is called every `progressEveryMs`.
 */
export async function pollJob(
  base,
  jobId,
  { intervalMs = 1500, timeoutMs = 10 * 60 * 1000, stallMs = null, onProgress = null, progressEveryMs = 60_000, now = Date.now } = {},
) {
  const started = now();
  let signature = null;
  let changedAt = started;
  let reportedAt = started;
  for (;;) {
    const res = await fetch(`${base}/api/v1/jobs/${jobId}`, { method: "GET" });
    if (!res.ok) {
      throw new Error(`poll → HTTP ${res.status}: ${(await res.text()).slice(0, 2000)}`);
    }
    const snap = await res.json();
    if (TERMINAL.has(snap.status)) {
      return snap;
    }
    const at = now();
    const next = jobSignature(snap);
    if (next !== signature) {
      signature = next;
      changedAt = at;
    }
    if (onProgress && at - reportedAt >= progressEveryMs) {
      reportedAt = at;
      onProgress(snap, at - started);
    }
    let reason = null;
    if (at - started > timeoutMs) {
      reason = `timed out after ${Math.round(timeoutMs / 1000)}s`;
    } else if (stallMs != null && at - changedAt > stallMs) {
      reason = `stalled: no change in status, progress, stage or message for ${Math.round(stallMs / 1000)}s`;
    }
    if (reason) {
      const canceled = await cancelJob(base, jobId);
      throw new Error(`job ${jobId} ${reason} (cancel ${canceled ? "requested" : "refused"}); last snapshot: ${describeJob(snap)}`);
    }
    await sleep(intervalMs);
  }
}

export async function downloadImage(base, projectId, relativePath) {
  const res = await fetch(`${base}/api/v1/projects/${projectId}/files/${relativePath}`, {
    method: "GET",
  });
  if (!res.ok) {
    throw new Error(`download → HTTP ${res.status}`);
  }
  const buf = Buffer.from(await res.arrayBuffer());
  if (buf.length === 0) {
    throw new Error("downloaded image was empty");
  }
  return buf;
}

/**
 * Submit one image job, wait for it (pollJob's `timeoutMs`, `stallMs` and `onProgress`) and
 * download its single PNG. Returns `{ png, job }` where `job` is the terminal snapshot (its
 * startedAt/completedAt/backend feed the tile report). A job that ends any other way throws with
 * its whole snapshot in the message.
 */
const resultAssetPath = (job) => job.result?.assets?.[0]?.file?.path;

/**
 * Re-read a completed job until its result names its asset file, for up to `waitMs`. The API now
 * reports a job completed only with its assets, but an API from before that change could answer
 * `completed` while it was still saving them (SW-7481: run 48367985202's first attempt at one tile
 * failed this way and its retry rendered the tile again), so a short wait here keeps the client
 * working against either.
 */
export async function awaitResultAsset(base, jobId, job, { waitMs = 30_000, intervalMs = 500, now = Date.now } = {}) {
  const until = now() + waitMs;
  let snap = job;
  while (!resultAssetPath(snap) && now() < until) {
    await sleep(intervalMs);
    const res = await fetch(`${base}/api/v1/jobs/${jobId}`, { method: "GET" });
    if (!res.ok) {
      throw new Error(`poll → HTTP ${res.status}: ${(await res.text()).slice(0, 2000)}`);
    }
    snap = await res.json();
  }
  if (!resultAssetPath(snap)) {
    throw new Error(
      `completed job had no result asset file path after ${Math.round(waitMs / 1000)}s; snapshot: ${describeJob(snap)}`,
    );
  }
  return snap;
}

export async function renderImage(base, payload, poll = {}) {
  const { assetWaitMs, ...pollOptions } = poll;
  const jobId = await submitJob(base, payload);
  let job = await pollJob(
    base,
    jobId,
    Object.fromEntries(Object.entries(pollOptions).filter(([, value]) => value != null)),
  );
  if (job.status !== "completed") {
    const reason = job.error || job.result?.error || job.status;
    throw new Error(
      `job ${job.status}: ${typeof reason === "string" ? reason : JSON.stringify(reason)}; snapshot: ${describeJob(job)}`,
    );
  }
  job = await awaitResultAsset(base, jobId, job, assetWaitMs == null ? {} : { waitMs: assetWaitMs });
  const png = await downloadImage(base, payload.projectId, resultAssetPath(job));
  return { png, job };
}

/**
 * Run `fn` up to `attempts` times, logging each retry. Resolves `{ ok, value, error }` and never
 * throws, so one item's failure never stops a batch.
 */
export async function withRetries(fn, { attempts = 3, label = "", log = console.warn, backoffMs = 1000 } = {}) {
  let error = null;
  for (let attempt = 1; attempt <= attempts; attempt += 1) {
    try {
      return { ok: true, value: await fn(attempt), error: null };
    } catch (err) {
      error = err;
      if (attempt < attempts) {
        log(`${label} retry ${attempt}/${attempts - 1} after: ${err.message}`);
        await sleep(backoffMs * attempt);
      }
    }
  }
  return { ok: false, value: null, error };
}
