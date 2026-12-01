import { apiFetch } from "../api.js";

// MiniMax-H3 RefMod route ownership (SW-6056, SW-6057, SW-6058). RefMods have their own catalog
// (never the LoRA one): list/get/rename/delete under /api/v1/ref-mods; portable files (import,
// inspect, export, relink) beside them; creation + preview under the owning project; creation
// options and presets under /api/v1/ref-mod-options and /api/v1/ref-mod-presets. Dynamic path
// identifiers are encoded as single segments; RequestInit (method, body, abort) stays intact.
const item = (refModId) => `/api/v1/ref-mods/${encodeURIComponent(refModId)}`;

export const refModsApi = {
  list: (token, options = {}) => apiFetch(`/api/v1/ref-mods`, token, options),
  item: (refModId, token, options = {}) => apiFetch(item(refModId), token, options),
  rename: (refModId, name, token) =>
    apiFetch(item(refModId), token, { method: "PATCH", body: JSON.stringify({ name }) }),
  // `body` is the multipart FormData of `refModImportForm`, or `{ sources }` for local paths.
  importFiles: (body, token) =>
    apiFetch(`/api/v1/ref-mods/import`, token, {
      method: "POST",
      body: body instanceof FormData ? body : JSON.stringify(body),
    }),
  inspect: (refModId, token, options = {}) => apiFetch(`${item(refModId)}/inspect`, token, options),
  // Resolves to the file as a Blob: `.safetensors` (upstream-loadable) or the legacy `.json`.
  exportFile: (refModId, { stripProvenance = false, sidecar = false } = {}, token) =>
    apiFetch(
      `${item(refModId)}/export?provenance=${stripProvenance ? "strip" : "keep"}&format=${
        sidecar ? "sidecar" : "safetensors"
      }`,
      token,
      { responseType: "blob" },
    ),
  relink: (refModId, body, token) =>
    apiFetch(`${item(refModId)}/relink`, token, {
      method: "POST",
      body: body instanceof FormData ? body : JSON.stringify(body),
    }),
  preview: (projectId, token, options = {}) =>
    apiFetch(`/api/v1/projects/${encodeURIComponent(projectId)}/ref-mods/preview`, token, options),
  createJob: (projectId, token, options = {}) =>
    apiFetch(`/api/v1/projects/${encodeURIComponent(projectId)}/ref-mods/jobs`, token, options),
  options: (token, options = {}) => apiFetch(`/api/v1/ref-mod-options`, token, options),
  presets: (token, options = {}) => apiFetch(`/api/v1/ref-mod-presets`, token, options),
  preset: (presetId, token, options = {}) =>
    apiFetch(`/api/v1/ref-mod-presets/${encodeURIComponent(presetId)}`, token, options),
};
