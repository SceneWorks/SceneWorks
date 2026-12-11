import { API_BASE_URL, apiFetch } from "../api.js";
import { projectFileUrl } from "./media.js";

// Header-authenticated file read for importing a saved dataset item into the library.
export function projectFileBlob(projectId, filePath, token, { signal } = {}) {
  const url = projectFileUrl(projectId, filePath, { ticket: false });
  return apiFetch(url.slice(API_BASE_URL.length), token, { responseType: "blob", signal });
}
