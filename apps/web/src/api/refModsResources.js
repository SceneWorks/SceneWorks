import { apiFetch } from "../api.js";

// MiniMax-H3 RefMod route ownership (SW-6056). RefMods have their own catalog (never the LoRA one):
// list/get/delete under /api/v1/ref-mods, and creation + token preview under the owning project.
// Dynamic path identifiers are encoded as single segments; RequestInit (method, body, abort) stays
// intact.
export const refModsApi = {
  list: (token, options = {}) => apiFetch(`/api/v1/ref-mods`, token, options),
  item: (refModId, token, options = {}) =>
    apiFetch(`/api/v1/ref-mods/${encodeURIComponent(refModId)}`, token, options),
  preview: (projectId, token, options = {}) =>
    apiFetch(`/api/v1/projects/${encodeURIComponent(projectId)}/ref-mods/preview`, token, options),
  createJob: (projectId, token, options = {}) =>
    apiFetch(`/api/v1/projects/${encodeURIComponent(projectId)}/ref-mods/jobs`, token, options),
};
