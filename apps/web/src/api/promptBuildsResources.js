import { apiFetch } from "./client.js";

// Saved Prompt Builder builds (SW-7477, E20): `/api/v1/prompt-builds`, one global list. Loaded by
// the builder's lazy chunk and the Preset Manager route, never by the initial bundle.
const BASE = "/api/v1/prompt-builds";
const one = (id) => `${BASE}/${encodeURIComponent(id)}`;

export const promptBuildsApi = {
  list: (token, options = {}) => apiFetch(BASE, token, options),
  create: (token, { name, build }) => apiFetch(BASE, token, { method: "POST", body: JSON.stringify({ name, build }) }),
  rename: (id, name, token) => apiFetch(one(id), token, { method: "PATCH", body: JSON.stringify({ name }) }),
  remove: (id, token) => apiFetch(one(id), token, { method: "DELETE" }),
};
