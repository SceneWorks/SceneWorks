// Prompt Builder persistence (SW-7477, feature SW-F401 E19/E20).
//
// E19, the session: the builder's last build for each target studio, so reopening the builder for
// the same studio restores its selections, step text, subject variant, pins and category states.
// It is stored with the UI preferences: the localStorage cache (`promptBuilderSessionStore.js`,
// seeded from the server on launch) answers a reopen at once, and the durable `promptBuilderSessions`
// preference (merged per studio on the server) carries it across restarts and to the web client.
// Roll history is never stored: it is a record of this visit's rolls, not part of the build.
//
// The session is keyed by shell and studio (`advanced-image`, `simple-video`, ...), not by model:
// the studios keep separate settings per shell, and a build is about the picture, which the user
// may send to any of the studio's models. It is app-wide rather than per project, because a build
// holds catalog picks and text, nothing that belongs to a project.
//
// E20, saved builds, go through `api/promptBuildsResources.js`; this module only reads them back.
// Every stored build, session or saved, is read through buildState.js `normalizeBuild`, and what it
// left out is described with `describeDroppedPick` so the user is told rather than surprised.
import { PROMPT_BUILDER_SESSIONS_STORAGE_KEY } from "../../promptBuilderSessionStore.js";
import { persistNavigationPreferences } from "../../uiPreferences.js";
import {
  DROP_NOT_IN_VARIANT,
  DROP_PIN_INVALID,
  DROP_PIN_NOT_PICKED,
  DROP_PIN_OFF_CATEGORY,
  DROP_PIN_UNKNOWN_CATEGORY,
  DROP_SINGLE_SELECT,
  DROP_UNKNOWN_CATEGORY,
  DROP_UNKNOWN_OPTION,
  normalizeBuild,
} from "./buildState.js";
import { SUBJECT_VARIANT_TITLES } from "./catalog.js";

// The studios a launch can come from, by the label every launch already carries (the studios' own
// buttons and the main-navigation targets use the same three labels).
const SESSION_STUDIOS = Object.freeze({
  "Image Studio": "image",
  "Video Studio": "video",
  "Character Studio": "character",
});

/** The session key for a launch, or null when the launch names no known studio. */
export function promptBuilderSessionKey(launch) {
  const studio = SESSION_STUDIOS[launch?.studioLabel];
  if (!studio) return null;
  return `${launch?.shell === "simple" ? "simple" : "advanced"}-${studio}`;
}

function readSessions() {
  try {
    const parsed = JSON.parse(window.localStorage.getItem(PROMPT_BUILDER_SESSIONS_STORAGE_KEY) ?? "null");
    return parsed && typeof parsed === "object" && !Array.isArray(parsed) ? parsed : {};
  } catch {
    return {};
  }
}

/**
 * The stored session for `key`, read through `normalizeBuild`: `{ build, dropped, unreadable }`, or
 * null when nothing is stored for it.
 */
export function readPromptBuilderSession(key, catalog) {
  if (!key) return null;
  const sessions = readSessions();
  if (!Object.prototype.hasOwnProperty.call(sessions, key)) return null;
  return normalizeBuild(sessions[key], catalog);
}

// The durable write is coalesced: typing in a step box changes the build on every key, and each
// PUT rewrites the preferences file. The cache write is immediate.
export const SESSION_WRITE_DELAY_MS = 750;
let pendingSessions = null;
let unsentSessions = {};
let writeTimer = null;

/** Store `build` as the session for `key`: now in the cache, shortly after on the server. */
export function writePromptBuilderSession(key, build) {
  if (!key) return;
  const sessions = readSessions();
  sessions[key] = build;
  try {
    window.localStorage.setItem(PROMPT_BUILDER_SESSIONS_STORAGE_KEY, JSON.stringify(sessions));
  } catch {
    // Quota or private mode: the server copy still carries it.
  }
  pendingSessions = { ...(pendingSessions ?? {}), [key]: build };
  clearTimeout(writeTimer);
  writeTimer = setTimeout(flushPromptBuilderSessions, SESSION_WRITE_DELAY_MS);
}

/**
 * Send the pending session writes now (the builder calls this when it closes). The server merges
 * per studio, so the patch repeats any studio whose earlier write has not finished yet rather than
 * risk the shared preference queue coalescing it away.
 */
export function flushPromptBuilderSessions() {
  clearTimeout(writeTimer);
  writeTimer = null;
  if (!pendingSessions) return Promise.resolve();
  const sessions = { ...unsentSessions, ...pendingSessions };
  pendingSessions = null;
  unsentSessions = sessions;
  return persistNavigationPreferences({ promptBuilderSessions: sessions }).then(() => {
    if (unsentSessions === sessions) unsentSessions = {};
  });
}

export function resetPromptBuilderSessionWritesForTests() {
  clearTimeout(writeTimer);
  writeTimer = null;
  pendingSessions = null;
  unsentSessions = {};
}

function dropReason(reason, variant) {
  switch (reason) {
    case DROP_UNKNOWN_OPTION:
      return "no longer in the catalog";
    case DROP_UNKNOWN_CATEGORY:
    case DROP_PIN_UNKNOWN_CATEGORY:
      return "its category is no longer in the catalog";
    case DROP_NOT_IN_VARIANT:
      return `not offered for ${SUBJECT_VARIANT_TITLES[variant] ?? variant}`;
    case DROP_SINGLE_SELECT:
      return "its category takes one pick";
    case DROP_PIN_NOT_PICKED:
      return "the option is not picked";
    case DROP_PIN_OFF_CATEGORY:
      return "its category is Off";
    case DROP_PIN_INVALID:
    default:
      return "it could not be read";
  }
}

const PIN_REASONS = new Set([DROP_PIN_INVALID, DROP_PIN_NOT_PICKED, DROP_PIN_OFF_CATEGORY, DROP_PIN_UNKNOWN_CATEGORY]);

/** One line naming a pick, pin or state `normalizeBuild` left out, and why. */
export function describeDroppedPick(item, catalog, variant) {
  const reason = dropReason(item.reason, variant);
  if (item.categoryId == null) return `${item.title} (${reason})`;
  const category = catalog.categoryById.get(item.categoryId)?.title ?? item.categoryId;
  if (item.optionId == null) return `${category} Roulette state (${reason})`;
  return `${category}: ${item.title}${PIN_REASONS.has(item.reason) ? " pin" : ""} (${reason})`;
}

/**
 * The notice for a build read back from storage: `{ message, dropped: [line] }`. `restored` is a
 * `normalizeBuild` result; `done` is the sentence for a build that was read, `failed` the one for
 * a build that could not be (the normalizer's reason follows it).
 */
export function storedBuildNotice(restored, catalog, { done, failed }) {
  if (restored.unreadable) return { message: `${failed} ${restored.unreadable}`, dropped: [] };
  const dropped = restored.dropped.map((item) => describeDroppedPick(item, catalog, restored.build.variant));
  if (!dropped.length) return { message: done, dropped };
  return {
    message: `${done} ${dropped.length === 1 ? "This item was left out" : `These ${dropped.length} items were left out`}:`,
    dropped,
  };
}
