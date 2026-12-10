import { apiFetch } from "./client.js";

// Saved Prompt Builder builds (SW-7477, E20): `/api/v1/prompt-builds`, one global list. Loaded by
// the builder's lazy chunk and the Preset Manager route, never by the initial bundle.
const BASE = "/api/v1/prompt-builds";
const one = (id) => `${BASE}/${encodeURIComponent(id)}`;

// Every save, rename and delete the server accepted is told to the lists that show saved builds.
// App renders the builder over the current page, so the Preset Manager's list stays mounted while a
// build is saved in the builder; this is how that list learns of the change without a remount.
// A change is `{ type: "saved", entry }`, `{ type: "renamed", id, name, entry }` or
// `{ type: "removed", id }`, where `entry` is the server's answer.
const changeListeners = new Set();

export function subscribePromptBuildChanges(listener) {
  changeListeners.add(listener);
  return () => changeListeners.delete(listener);
}

function announce(change) {
  for (const listener of changeListeners) listener(change);
}

export const promptBuildsApi = {
  list: (token, options = {}) => apiFetch(BASE, token, options),
  create: async (token, { name, build }) => {
    const entry = await apiFetch(BASE, token, { method: "POST", body: JSON.stringify({ name, build }) });
    announce({ type: "saved", entry });
    return entry;
  },
  rename: async (id, name, token) => {
    const entry = await apiFetch(one(id), token, { method: "PATCH", body: JSON.stringify({ name }) });
    announce({ type: "renamed", id, name, entry });
    return entry;
  },
  remove: async (id, token) => {
    const result = await apiFetch(one(id), token, { method: "DELETE" });
    announce({ type: "removed", id });
    return result;
  },
};
