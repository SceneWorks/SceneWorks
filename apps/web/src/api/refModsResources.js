import { apiFetch } from "../api.js";

// MiniMax-H3 RefMod route ownership (SW-6056, SW-6057, SW-6058). RefMods have their own catalog
// (never the LoRA one), in the global library or a project's: list/get/rename/delete under
// /api/v1/ref-mods; portable files (import, inspect, export, relink) beside them; creation + preview
// under the owning project; creation options and presets under /api/v1/ref-mod-options and
// /api/v1/ref-mod-presets. `projectId` names the project whose library is searched with the global
// one. Dynamic path identifiers are encoded as single segments; RequestInit stays intact.
const item = (refModId) => `/api/v1/ref-mods/${encodeURIComponent(refModId)}`;

function withQuery(path, params) {
  const query = new URLSearchParams();
  for (const [key, value] of Object.entries(params)) {
    if (value !== undefined && value !== null && value !== "") query.set(key, String(value));
  }
  const text = query.toString();
  return text ? `${path}?${text}` : path;
}

const body = (value) => (value instanceof FormData ? value : JSON.stringify(value));

export const refModsApi = {
  list: (token, options = {}, projectId) =>
    apiFetch(withQuery(`/api/v1/ref-mods`, { projectId }), token, options),
  item: (refModId, token, options = {}, projectId) =>
    apiFetch(withQuery(item(refModId), { projectId }), token, options),
  rename: (refModId, name, token, projectId) =>
    apiFetch(withQuery(item(refModId), { projectId }), token, {
      method: "PATCH",
      body: JSON.stringify({ name }),
    }),
  // `payload` is the multipart FormData of `refModImportForm`, or `{ sources, scope, projectId }`
  // for host paths, Hugging Face repo files and URLs (those two queue a download-import job).
  importFiles: (payload, token) =>
    apiFetch(`/api/v1/ref-mods/import`, token, { method: "POST", body: body(payload) }),
  inspect: (refModId, token, options = {}, projectId) =>
    apiFetch(withQuery(`${item(refModId)}/inspect`, { projectId }), token, options),
  // Resolves to the file as a Blob: `.safetensors` (upstream-loadable) or the legacy `.json`.
  exportFile: (refModId, { stripProvenance = false, sidecar = false, projectId } = {}, token) =>
    apiFetch(
      withQuery(`${item(refModId)}/export`, {
        projectId,
        provenance: stripProvenance ? "strip" : "keep",
        format: sidecar ? "sidecar" : "safetensors",
      }),
      token,
      { responseType: "blob" },
    ),
  relink: (refModId, payload, token, projectId) =>
    apiFetch(withQuery(`${item(refModId)}/relink`, { projectId }), token, {
      method: "POST",
      body: body(payload),
    }),
  preview: (projectId, token, options = {}) =>
    apiFetch(`/api/v1/projects/${encodeURIComponent(projectId)}/ref-mods/preview`, token, options),
  createJob: (projectId, token, options = {}) =>
    apiFetch(`/api/v1/projects/${encodeURIComponent(projectId)}/ref-mods/jobs`, token, options),
  // SW-6061: one RefMod per training dataset — per-item plans, and one batch job.
  batchPreview: (projectId, token, options = {}) =>
    apiFetch(`/api/v1/projects/${encodeURIComponent(projectId)}/ref-mods/batch/preview`, token, options),
  createBatchJob: (projectId, token, options = {}) =>
    apiFetch(`/api/v1/projects/${encodeURIComponent(projectId)}/ref-mods/batch/jobs`, token, options),
  options: (token, options = {}) => apiFetch(`/api/v1/ref-mod-options`, token, options),
  presets: (token, options = {}) => apiFetch(`/api/v1/ref-mod-presets`, token, options),
  preset: (presetId, token, options = {}) =>
    apiFetch(`/api/v1/ref-mod-presets/${encodeURIComponent(presetId)}`, token, options),
};
