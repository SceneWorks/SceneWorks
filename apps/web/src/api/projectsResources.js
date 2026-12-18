import { apiFetch } from "../api.js";

// projects route ownership. Dynamic path identifiers are encoded as single segments;
// serialized query suffixes and RequestInit (including multipart and abort) stay intact.
export const projectsApi = {
  longVideoHistory: (projectId, token, { before, signal } = {}) => {
    const query = before ? `?before=${encodeURIComponent(before)}` : "";
    return apiFetch(`/api/v1/projects/${encodeURIComponent(projectId)}/long-video${query}`, token, { signal });
  },
  projects: (token, options = {}) =>
    apiFetch(`/api/v1/projects`, token, options),
};
