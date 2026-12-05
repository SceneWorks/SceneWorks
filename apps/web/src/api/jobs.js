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
export function submitJobRequest(path, token, options) {
  return apiFetch(path, token, options);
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
