// The Prompt Builder's last build per target studio (SW-7477, E19): the localStorage cache of the
// durable `promptBuilderSessions` UI preference. Kept apart from the builder's own modules because
// App.jsx seeds it on launch, and App's static imports are the initial bundle; writing a session
// lives in the builder's lazy chunk (screens/promptBuilder/persistence.js).
import { persistNavigationPreferences } from "./uiPreferences.js";

export const PROMPT_BUILDER_SESSIONS_STORAGE_KEY = "sceneworks-prompt-builder-sessions";

const isPlainObject = (value) => Boolean(value) && typeof value === "object" && !Array.isArray(value);

/** Every cached session by key (`{}` when there is none or the cache cannot be read). */
export function readPromptBuilderSessionCache() {
  try {
    const parsed = JSON.parse(window.localStorage.getItem(PROMPT_BUILDER_SESSIONS_STORAGE_KEY) ?? "null");
    return isPlainObject(parsed) ? parsed : {};
  } catch {
    return {};
  }
}

/** When a stored session was written (`updatedAt`, ms since the epoch; 0 when it has none). */
export function promptBuilderSessionStamp(session) {
  return Number.isFinite(session?.updatedAt) ? session.updatedAt : 0;
}

// Seed the cache from the durable server copy on launch (App.jsx, after GET /api/v1/ui-preferences).
// The desktop shell's per-launch origin starts every launch with empty localStorage, so this is
// what lets a builder reopened after a restart find its last build.
//
// Per key, the newer copy wins by `updatedAt`, and a key only the cache has is kept: a browser whose
// last change never reached the server (closed before the write went out) keeps that change instead
// of having the older server copy restored over it. Those newer cached sessions are sent to the
// server now, so other clients see them too.
//
// An absent server value means the server holds no session yet (the GET leaves the field out when
// it is empty), not that it is unknown: every cached session is then unconfirmed and is sent. This
// covers a browser whose first session writes never reached the server; the writer's own record of
// unconfirmed sessions does not outlive a reload. App calls this only after a successful GET.
export function seedPromptBuilderSessionsFromServer(serverValue) {
  const serverSessions = isPlainObject(serverValue) ? serverValue : {};
  const cached = readPromptBuilderSessionCache();
  const merged = { ...cached };
  const newerHere = {};
  for (const [key, session] of Object.entries(serverSessions)) {
    if (!(key in cached) || promptBuilderSessionStamp(session) > promptBuilderSessionStamp(cached[key])) {
      merged[key] = session;
    }
  }
  for (const [key, session] of Object.entries(cached)) {
    if (!(key in serverSessions) || promptBuilderSessionStamp(session) > promptBuilderSessionStamp(serverSessions[key])) {
      newerHere[key] = session;
    }
  }
  try {
    window.localStorage.setItem(PROMPT_BUILDER_SESSIONS_STORAGE_KEY, JSON.stringify(merged));
  } catch {
    // localStorage unavailable: the builder opens on a fresh build.
  }
  if (Object.keys(newerHere).length) persistNavigationPreferences({ promptBuilderSessions: newerHere });
}
