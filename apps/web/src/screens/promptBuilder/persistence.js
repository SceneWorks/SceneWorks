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
import { PROMPT_BUILDER_SESSIONS_STORAGE_KEY, readPromptBuilderSessionCache } from "../../promptBuilderSessionStore.js";
import { persistNavigationPreferences, putUiPreferences } from "../../uiPreferences.js";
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

// The studio ids a launch carries in `launch.studio` (set by each studio's Prompt Builder button and
// by the main-navigation targets, promptBuilderTargets.js), never the display label.
const SESSION_STUDIOS = Object.freeze(["image", "video", "character"]);

/** The session key for a launch, or null when the launch names no known studio. */
export function promptBuilderSessionKey(launch) {
  const studio = launch?.studio;
  if (!SESSION_STUDIOS.includes(studio)) return null;
  return `${launch?.shell === "simple" ? "simple" : "advanced"}-${studio}`;
}

/**
 * The stored session for `key`, read through `normalizeBuild`: `{ build, dropped, unreadable }`, or
 * null when nothing is stored for it.
 */
export function readPromptBuilderSession(key, catalog) {
  if (!key) return null;
  const sessions = readPromptBuilderSessionCache();
  if (!Object.prototype.hasOwnProperty.call(sessions, key)) return null;
  return normalizeBuild(sessions[key], catalog);
}

// The durable write is coalesced: typing in a step box changes the build on every key, and each
// PUT rewrites the preferences file. The cache write is immediate.
//
// What reaches the server, and when: a change goes out SESSION_WRITE_DELAY_MS after the last one,
// and at once when the builder closes. A session stays unconfirmed until a PUT carrying it succeeds;
// a failed PUT leaves it unconfirmed, and the next flush (the next change, the builder closing, the
// page being hidden or unloaded) sends it again. When the page is hidden or unloaded the unconfirmed
// sessions are sent with `keepalive`, which lets the request outlive the page, but the browser may
// still drop it (a keepalive body is capped at 64 KiB, and a killed process sends nothing). A change
// that never reached the server is still in this browser's cache, and the next launch sends it
// (promptBuilderSessionStore.js). The desktop shell gives the page no quit event to flush on, and
// its cache does not outlive a launch, so a change made within SESSION_WRITE_DELAY_MS of quitting
// the desktop app can be lost.
export const SESSION_WRITE_DELAY_MS = 750;
let unconfirmedSessions = {};
let writeTimer = null;
let pageExitFlushInstalled = false;

/** Store `build` as the session for `key`: now in the cache, shortly after on the server. */
export function writePromptBuilderSession(key, build) {
  if (!key) return;
  // The stamp lets the launch seed keep the newer of the cached and the server copy.
  const session = { ...build, updatedAt: Date.now() };
  const sessions = readPromptBuilderSessionCache();
  sessions[key] = session;
  try {
    window.localStorage.setItem(PROMPT_BUILDER_SESSIONS_STORAGE_KEY, JSON.stringify(sessions));
  } catch {
    // Quota or private mode: the server copy still carries it.
  }
  unconfirmedSessions = { ...unconfirmedSessions, [key]: session };
  installPageExitFlush();
  clearTimeout(writeTimer);
  writeTimer = setTimeout(flushPromptBuilderSessions, SESSION_WRITE_DELAY_MS);
}

// A PUT carrying `sessions` succeeded: those entries are on the server, unless a newer write for
// the same key arrived meanwhile.
function confirmSessions(sessions) {
  const remaining = { ...unconfirmedSessions };
  for (const [key, session] of Object.entries(sessions)) {
    if (remaining[key] === session) delete remaining[key];
  }
  unconfirmedSessions = remaining;
}

/**
 * Send every unconfirmed session now (the builder calls this when it closes). Resolves true when
 * they were stored. The patch repeats every unconfirmed studio, because the shared preference
 * queue replaces a waiting patch's `promptBuilderSessions` with the newer one.
 */
export function flushPromptBuilderSessions() {
  clearTimeout(writeTimer);
  writeTimer = null;
  const sessions = unconfirmedSessions;
  if (!Object.keys(sessions).length) return Promise.resolve(true);
  return persistNavigationPreferences({ promptBuilderSessions: sessions }).then((stored) => {
    if (stored) confirmSessions(sessions);
    return stored;
  });
}

// The page is going away (or may be discarded while hidden): the preference queue would wait for
// any PUT already in flight, so this request goes straight out with `keepalive`.
function flushOnPageExit() {
  clearTimeout(writeTimer);
  writeTimer = null;
  const sessions = unconfirmedSessions;
  if (!Object.keys(sessions).length) return;
  try {
    putUiPreferences({ promptBuilderSessions: sessions }, { keepalive: true }).then(
      () => confirmSessions(sessions),
      () => {},
    );
  } catch {
    // The browser refused the request outright; the sessions stay unconfirmed.
  }
}

function onVisibilityChange() {
  if (document.visibilityState === "hidden") flushOnPageExit();
}

function installPageExitFlush() {
  if (pageExitFlushInstalled || typeof window === "undefined") return;
  pageExitFlushInstalled = true;
  window.addEventListener("pagehide", flushOnPageExit);
  document.addEventListener("visibilitychange", onVisibilityChange);
}

export function resetPromptBuilderSessionWritesForTests() {
  clearTimeout(writeTimer);
  writeTimer = null;
  unconfirmedSessions = {};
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
