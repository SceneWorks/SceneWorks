import { API_BASE_URL, withMediaTicket } from "../api.js";

export function catalogThumbnailUrl(catalogId, recordId) {
  return withMediaTicket(`${API_BASE_URL}/api/v1/catalogs/${encodeURIComponent(catalogId)}/records/${encodeURIComponent(recordId)}/thumbnail`);
}
export function videoDatasetExportUrl(projectId, datasetId) {
  return withMediaTicket(`${API_BASE_URL}/api/v1/projects/${encodeURIComponent(projectId)}/training/datasets/${encodeURIComponent(datasetId)}/video-export`);
}
export function catalogVideoUrl(catalogId, recordId) {
  return withMediaTicket(`${API_BASE_URL}/api/v1/catalogs/${encodeURIComponent(catalogId)}/records/${encodeURIComponent(recordId)}/video`);
}
