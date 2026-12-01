import { apiFetch } from "../api.js";

// MiniMax-H3 RefMod route ownership (SW-6056, SW-6057). RefMods have their own catalog (never the
// LoRA one): list/get/delete under /api/v1/ref-mods; creation + preview under the owning project;
// creation options and presets under /api/v1/ref-mod-options and /api/v1/ref-mod-presets. Dynamic
// path identifiers are encoded as single segments; RequestInit (method, body, abort) stays intact.
export const refModsApi = {
  list: (token, options = {}) => apiFetch(`/api/v1/ref-mods`, token, options),
  item: (refModId, token, options = {}) =>
    apiFetch(`/api/v1/ref-mods/${encodeURIComponent(refModId)}`, token, options),
  preview: (projectId, token, options = {}) =>
    apiFetch(`/api/v1/projects/${encodeURIComponent(projectId)}/ref-mods/preview`, token, options),
  createJob: (projectId, token, options = {}) =>
    apiFetch(`/api/v1/projects/${encodeURIComponent(projectId)}/ref-mods/jobs`, token, options),
  options: (token, options = {}) => apiFetch(`/api/v1/ref-mod-options`, token, options),
  presets: (token, options = {}) => apiFetch(`/api/v1/ref-mod-presets`, token, options),
  preset: (presetId, token, options = {}) =>
    apiFetch(`/api/v1/ref-mod-presets/${encodeURIComponent(presetId)}`, token, options),
};
