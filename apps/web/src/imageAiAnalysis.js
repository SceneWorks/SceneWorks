import { apiFetch } from "./api.js";
import { JOB_PATHS } from "./api/jobs.js";
import { pollJobToCompletion } from "./pollJob.js";

export const AI_ANALYSIS_INTERPRETATIONS = Object.freeze({
  strong: "Strong evidence",
  low: "Low evidence",
  inconclusive: "Inconclusive",
});

function analysisRequestId() {
  // getRandomValues is also available when users open the web UI over LAN HTTP.
  const bytes = crypto.getRandomValues(new Uint8Array(16));
  bytes[6] = (bytes[6] & 0x0f) | 0x40;
  bytes[8] = (bytes[8] & 0x3f) | 0x80;
  const hex = Array.from(bytes, (byte) => byte.toString(16).padStart(2, "0")).join("");
  return [hex.slice(0, 8), hex.slice(8, 12), hex.slice(12, 16), hex.slice(16, 20), hex.slice(20)].join("-");
}

function analysisResult({ id, result }, projectId) {
  const { score, interpretation, detectorVersion, diagnostics } = result ?? {};
  const diagnosticRoot = `${JOB_PATHS.imageAiAnalysis(projectId)}/${encodeURIComponent(id)}/diagnostics/`;
  const path = (kind) => diagnostics?.[kind] === diagnosticRoot + kind ? diagnostics[kind] : null;
  const base = path("base");
  const residual = path("residual");
  const spectrum = path("spectrum");
  if (!Number.isFinite(score) || score < 0 || score > 100 ||
      !Object.hasOwn(AI_ANALYSIS_INTERPRETATIONS, interpretation) ||
      typeof detectorVersion !== "string" || !detectorVersion.trim() ||
      !base || !residual || !spectrum) {
    throw new Error("The analysis job returned incomplete results.");
  }
  return {
    score,
    interpretation,
    detectorVersion,
    diagnostics: {
      base,
      residual,
      spectrum,
      ela: path("ela"),
      region: path("region"),
    },
  };
}

export function runImageAiAnalysis({ projectId, assetId, datasetPath, file, signal, token }) {
  const requestId = analysisRequestId();
  const body = new FormData();
  if (assetId) body.append("assetId", assetId);
  else if (datasetPath) body.append("datasetPath", datasetPath);
  else body.append("file", file);
  return pollJobToCompletion({
    createPath: `${JOB_PATHS.imageAiAnalysis(projectId)}?requestId=${requestId}`,
    body,
    deadlineMs: 300000,
    resolveResult: (job) => analysisResult(job, projectId),
    signal,
    token,
    cancelOnExit: true,
    cancelBeforeReceipt: (cancelSignal) => apiFetch(
      JOB_PATHS.cancelImageAiAnalysisSubmission(projectId, requestId),
      token,
      { method: "POST", signal: cancelSignal },
    ),
    startError: "Could not start image analysis.",
    failureError: "Image analysis failed.",
    timeoutError: "Image analysis timed out.",
  });
}

export function fetchImageAiDiagnostic(path, token, signal) {
  return apiFetch(path, token, { responseType: "blob", signal });
}
