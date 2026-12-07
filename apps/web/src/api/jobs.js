import { openEventStream } from "./client.js";
import { apiFetch, eventUrl } from "../api.js";

// Job producers (editor, batch, prompt tools) deliberately share endpoint values
// with their pure body builders. Keep route selection in this domain, including
// generic jobs and every specialized job surface supported by those builders.
export const JOB_PATHS = Object.freeze({
  generic: "/api/v1/jobs", video: "/api/v1/video/jobs", audio: "/api/v1/audio/jobs",
  image: "/api/v1/image/jobs", vqa: "/api/v1/image/vqa/jobs",
  interleave: "/api/v1/image/interleave/jobs", vector: "/api/v1/image/vectorize/jobs",
  vectorPrompt: "/api/v1/image/vectorize/prompt/jobs", depth: "/api/v1/image/depth/jobs",
  refine: "/api/v1/prompts/refine", compareFaces: "/api/v1/face-likeness/compare",
  imageAiAnalysis: (projectId) => `/api/v1/projects/${encodeURIComponent(projectId)}/ai-analysis/jobs`,
  cancelImageAiAnalysisSubmission: (projectId, requestId) =>
    `/api/v1/projects/${encodeURIComponent(projectId)}/ai-analysis/submissions/${encodeURIComponent(requestId)}/cancel`,
});
const submitWarningListeners = new Set();

const BYTES_PER_GIB = 1024 ** 3;

export function formatMemoryWarning(warning) {
  if (!warning || typeof warning !== "object") return null;
  if (typeof warning.message === "string" && warning.message.trim()) {
    return warning.message.trim();
  }
  const minBytes = Number(warning.minimumBytes);
  const budgetBytes = Number(warning.budgetBytes);
  if (!Number.isFinite(minBytes) || !Number.isFinite(budgetBytes)) return null;
  const minGib = (minBytes / BYTES_PER_GIB).toFixed(1);
  const budgetGib = (budgetBytes / BYTES_PER_GIB).toFixed(1);
  const basis = warning.basis ? ` (${warning.basis})` : "";
  const budgetLabel = warning.phase === "submit" ? "capacity" : "available memory";
  const subject = warning.model
    ? (warning.tier ? `${warning.model} (${warning.tier})` : warning.model)
    : "This job";
  const isMacUnified = warning.domain === "unified_memory" || String(warning.backend ?? "").toLowerCase() === "mlx";
  if (isMacUnified) {
    return `${subject} needs at least ${minGib} GiB${basis}, above this Mac's ${budgetLabel} of ${budgetGib} GiB. It may run out of memory and slow the machine before the memory guard stops it.`;
  }
  return `${subject} needs at least ${minGib} GiB${basis}, above the ${budgetLabel} of ${budgetGib} GiB. It may run out of memory.`;
}

export function jobMemoryWarning(job) {
  const warning = job?.memoryWarning ?? null;
  const text = formatMemoryWarning(warning);
  return warning && text ? { warning, text } : null;
}

export function subscribeJobSubmitWarnings(listener) {
  submitWarningListeners.add(listener);
  return () => submitWarningListeners.delete(listener);
}

export function notifyJobSubmitWarning(job) {
  const details = jobMemoryWarning(job);
  if (!details) return null;
  for (const listener of submitWarningListeners) {
    listener(details.warning, job, details.text);
  }
  return details;
}

export function submitJobRequest(path, token, options) {
  const request = apiFetch(path, token, options);
  request.then(notifyJobSubmitWarning, () => {});
  return request;
}
export function submitImageEditorJob(path, token, body) {
  return submitJobRequest(path, token, {
    method: "POST",
    body: JSON.stringify({ ...body, fromImageEditor: true }),
  });
}
export function jobActionRequest(jobId, action, token, options) {
  if (action === "continue-training") {
    return apiFetch(`/api/v1/training/jobs/${encodeURIComponent(jobId)}/continue`, token, options);
  }
  return apiFetch(`/api/v1/jobs/${encodeURIComponent(jobId)}/${encodeURIComponent(action)}`, token, options);
}
export function jobEventsUrl(ticket) {
  return eventUrl("/api/v1/jobs/events", ticket);
}

export function jobEventsSource(ticket) {
  return openEventStream(jobEventsUrl(ticket));
}
