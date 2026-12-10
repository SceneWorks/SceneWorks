// The Prompt Builder's last build per target studio (SW-7477, E19): the localStorage cache of the
// durable `promptBuilderSessions` UI preference. Kept apart from the builder's own modules because
// App.jsx seeds it after sign-in (loading this module then, so none of it is in the initial bundle);
// writing a session lives in the builder's lazy chunk (screens/promptBuilder/persistence.js).
import { apiFetch } from "./api/client.js";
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

// A session holds the user's draft prompt text, so the server never sends sessions on the public
// preferences read (which paints the shell before sign-in); this token-gated route serves them.
const PROMPT_BUILDER_SESSIONS_PATH = "/api/v1/ui-preferences/prompt-builder-sessions";

/**
 * Read the server's sessions with the access token and seed the cache from them (App.jsx, once the
 * access gate has let this client in). Resolves true when the read succeeded; a refused or failed
 * read changes nothing, so the cache is never reconciled against sessions this client cannot see.
 */
export async function loadPromptBuilderSessionsFromServer(token) {
  let body;
  try {
    body = await apiFetch(PROMPT_BUILDER_SESSIONS_PATH, token);
  } catch {
    return false;
  }
  if (!isPlainObject(body?.promptBuilderSessions)) return false;
  seedPromptBuilderSessionsFromServer(body.promptBuilderSessions);
  return true;
}

// Seed the cache from the durable server copy. The desktop shell's per-launch origin starts every
// launch with empty localStorage, so this is what lets a builder reopened after a restart find its
// last build.
//
// Per key, the newer copy wins by `updatedAt`, and a key only the cache has is kept: a browser whose
// last change never reached the server (closed before the write went out) keeps that change instead
// of having the older server copy restored over it. Those newer cached sessions are sent to the
// server now, so other clients see them too.
//
// `serverSessions` is the map an authenticated read returned: the gated route always sends one, `{}`
// when the server holds none, and then every cached session is unconfirmed and is sent (a browser
// whose first session writes never reached the server; the writer's own record of unconfirmed
// sessions does not outlive a reload). Anything else means the server's sessions are unknown (the
// read was refused or never happened), and nothing is reconciled or sent.
export function seedPromptBuilderSessionsFromServer(serverSessions) {
  if (!isPlainObject(serverSessions)) return;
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
