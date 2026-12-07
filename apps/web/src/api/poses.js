import { API_BASE_URL, apiFetch, withMediaTicket } from "../api.js";

export const posesApi = {
  sources: (token, options) => apiFetch("/api/v1/poses/sources", token, options),
  collection: (token, options) => apiFetch("/api/v1/poses", token, options),
};

export function posePreviewUrl(jobId, skeletonFile) {
  return withMediaTicket(`${API_BASE_URL}/api/v1/poses/preview/${encodeURIComponent(jobId)}/${encodeURIComponent(skeletonFile)}`);
}
