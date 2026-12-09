import { useEffect, useState } from "react";
import { emptyBuild, hasUnreturnedWork } from "./buildState.js";
import {
  flushPromptBuilderSessions,
  promptBuilderSessionKey,
  readPromptBuilderSession,
  storedBuildNotice,
  writePromptBuilderSession,
} from "./persistence.js";

// SW-7477 (E19): the builder's session for its target studio, read once when the builder opens.
// `initialBuild` seeds the build reducer and `notice` says what came back (and what was left out).
//
// The Exit guard asks only about work done since the builder opened, or since the user last loaded
// or saved a build. A restored session is not unsaved work until the user changes it: it is already
// stored, so leaving cannot lose it. `isModified(build)` answers that, and `markBaseline` moves the
// reference point after a load or a save.
//
// Every change is stored as the session as it happens, so a crash or a close that asks nothing
// keeps it. Confirming the discard question puts the session back to the reference point, because
// "discard" must mean this visit's picks are gone: `discard()` does that.
function openSession(launch, catalog) {
  const key = promptBuilderSessionKey(launch);
  const restored = readPromptBuilderSession(key, catalog);
  const initialBuild = restored?.build ?? emptyBuild();
  const studio = launch?.studioLabel ?? "this studio";
  const worthSaying = restored && (restored.unreadable || restored.dropped.length || hasUnreturnedWork(initialBuild));
  const notice = worthSaying
    ? storedBuildNotice(restored, catalog, {
      done: `Restored your last build for ${studio}.`,
      failed: `Your last build for ${studio} could not be restored.`,
    })
    : null;
  let baseline = initialBuild;
  let stored = initialBuild;
  return {
    key,
    initialBuild,
    notice,
    isModified: (build) => build !== baseline,
    markBaseline: (build) => {
      baseline = build;
    },
    store: (build) => {
      if (!key || build === stored) return;
      stored = build;
      writePromptBuilderSession(key, build);
    },
    // The builder closes right after (no change can be stored in between). If something else
    // refuses the navigation and it stays open, its next change is stored as usual.
    discard: () => {
      if (key && stored !== baseline) {
        stored = baseline;
        writePromptBuilderSession(key, baseline);
      }
      flushPromptBuilderSessions();
    },
  };
}

export function usePromptBuilderSession(launch, catalog) {
  const [session] = useState(() => openSession(launch, catalog));
  // The pending durable write goes out when the builder closes, whichever way it closes.
  useEffect(() => () => {
    flushPromptBuilderSessions();
  }, []);
  return session;
}

/** Store every change to `build` as the session (E19). */
export function useStorePromptBuilderSession(session, build) {
  useEffect(() => {
    session.store(build);
  }, [session, build]);
}
