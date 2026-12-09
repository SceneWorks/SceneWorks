// The Prompt Builder's last build per target studio (SW-7477, E19): the localStorage cache of the
// durable `promptBuilderSessions` UI preference. Kept apart from the builder's own modules because
// App.jsx seeds it on launch, and App's static imports are the initial bundle; reading and writing
// a session live in the builder's lazy chunk (screens/promptBuilder/persistence.js).

export const PROMPT_BUILDER_SESSIONS_STORAGE_KEY = "sceneworks-prompt-builder-sessions";

// Seed the cache from the durable server copy on launch (App.jsx, after GET /api/v1/ui-preferences).
// The desktop shell's per-launch origin starts every launch with empty localStorage, so this is
// what lets a builder reopened after a restart find its last build.
export function seedPromptBuilderSessionsFromServer(sessions) {
  if (!sessions || typeof sessions !== "object" || Array.isArray(sessions)) return;
  try {
    window.localStorage.setItem(PROMPT_BUILDER_SESSIONS_STORAGE_KEY, JSON.stringify(sessions));
  } catch {
    // localStorage unavailable: the builder opens on a fresh build.
  }
}
