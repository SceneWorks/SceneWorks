import { useCallback, useMemo, useState } from "react";

// Help navigation state (SW-7491). App owns one instance and hands it to both shells, so the
// open topic, its section and the page to return to survive a remount of the Help screen and
// can later be mirrored to the address bar (`#help/<topic>/<anchor>`, SW-7492).
//
// State:
//   topic    the open topic id, or null for Help home
//   anchor   the section to show inside `topic`, or null for its top
//   context  a pending `{ mode, page, subView }` from the help icon. The lazy Help screen
//            resolves it against the topic index (help/helpContext.js resolveHelpTarget) and
//            commits the result with `settle`, so no topic metadata enters the initial bundle.
//   origin   `{ mode, page, label }` of the page the help icon or a HelpLink was used on, or
//            null. Drives the "Back to <label>" control.
//   request  bumps on every navigation, so the screen re-scrolls even to the same section.
//
// This module is in the initial bundle: keep it free of topic content.

const HOME = Object.freeze({ topic: null, anchor: null, context: null, origin: null, request: 0 });

export function useHelpNavigation() {
  const [state, setState] = useState(HOME);

  // The sidebar's Help item: Help home, with no page to go back to.
  const openHome = useCallback(() => {
    setState((current) => ({ ...HOME, request: current.request + 1 }));
  }, []);

  // The top-bar help icon: open the topic for `context`, remembering `origin` for Back.
  const openFor = useCallback((context, origin) => {
    setState((current) => ({ topic: null, anchor: null, context, origin: origin ?? null, request: current.request + 1 }));
  }, []);

  // A HelpLink or an InfoTip "Learn more" (SW-7493): open `topic` at `anchor`, remembering
  // `origin` for Back. A missing topic or anchor degrades to Help home or the topic top.
  const openTopic = useCallback((topic, anchor, origin) => {
    setState((current) => ({ topic: topic ?? null, anchor: topic ? anchor ?? null : null, context: null, origin: origin ?? null, request: current.request + 1 }));
  }, []);

  // Navigation inside Help (tree, links, related topics). Keeps the origin, so Back still
  // returns to the page the user came from. `showTopic(null)` shows Help home.
  const showTopic = useCallback((topic, anchor = null) => {
    setState((current) => ({ ...current, topic: topic ?? null, anchor: topic ? anchor ?? null : null, context: null, request: current.request + 1 }));
  }, []);

  // The Help screen's commit of a resolved `context`; not a new navigation.
  const settle = useCallback((topic, anchor = null) => {
    setState((current) => (current.context ? { ...current, topic: topic ?? null, anchor: anchor ?? null, context: null } : current));
  }, []);

  return useMemo(
    () => ({ ...state, openHome, openFor, openTopic, showTopic, settle }),
    [state, openHome, openFor, openTopic, showTopic, settle],
  );
}
