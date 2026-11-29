import { apiFetch } from "./api.js";
import { JOB_PATHS } from "./api/jobs.js";
import { pollJobToCompletion } from "./pollJob.js";

export const AI_ANALYSIS_INTERPRETATIONS = Object.freeze({
  strong: "Strong evidence",
  low: "Low evidence",
  inconclusive: "Inconclusive",
});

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

export function runImageAiAnalysis({ projectId, assetId, file, signal, token }) {
  const body = new FormData();
  if (assetId) body.append("assetId", assetId);
  else body.append("file", file);
  return pollJobToCompletion({
    createPath: JOB_PATHS.imageAiAnalysis(projectId),
    body,
    deadlineMs: 300000,
    resolveResult: (job) => analysisResult(job, projectId),
    signal,
    token,
    cancelOnExit: true,
    startError: "Could not start image analysis.",
    failureError: "Image analysis failed.",
    timeoutError: "Image analysis timed out.",
  });
}

export function fetchImageAiDiagnostic(path, token, signal) {
  return apiFetch(path, token, { responseType: "blob", signal });
}
