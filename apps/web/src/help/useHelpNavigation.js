import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { helpAddress, readHelpAddress } from "./helpAddress.js";

// Help navigation state (SW-7491). App owns one instance and hands it to both shells, so the
// open topic, its section and the page to return to survive a remount of the Help screen, and
// useHelpAddress mirrors them to the browser address (`#help/<topic>/<anchor>`, SW-7492).
//
// State:
//   topic    the open topic id, or null for Help home
//   anchor   the section to show inside `topic`, or null for its top
//   context  a pending `{ mode, page, subView }` from the help icon. The lazy Help screen
//            resolves it against the topic index (help/helpContext.js resolveHelpTarget) and
//            commits the result with `settle`, so no topic metadata enters the initial bundle.
//   origin   `{ mode, page, label }` of the page the help icon was pressed on, or null. Drives
//            the "Back to <label>" control.
//   request  bumps on every navigation, so the screen re-scrolls even to the same section.
//   entry    how the next address write records history: "push" (a navigation) or "replace"
//            (the Help screen corrected a topic or section that does not exist).
//
// This module is in the initial bundle: keep it free of topic content.

const HOME = Object.freeze({ topic: null, anchor: null, context: null, origin: null, request: 0, entry: "push" });

// `start` is `{ topic, anchor }` from the address the app loaded at (readHelpAddress), or null.
export function useHelpNavigation(start = null) {
  const [state, setState] = useState(() => (start ? { ...HOME, topic: start.topic, anchor: start.anchor } : HOME));

  // The sidebar's Help item: Help home, with no page to go back to.
  const openHome = useCallback(() => {
    setState((current) => ({ ...HOME, request: current.request + 1 }));
  }, []);

  // The top-bar help icon: open the topic for `context`, remembering `origin` for Back.
  const openFor = useCallback((context, origin) => {
    setState((current) => ({ ...HOME, context, origin: origin ?? null, request: current.request + 1 }));
  }, []);

  // Navigation inside Help (tree, links, search, related topics, back/forward). Keeps the
  // origin, so Back still returns to the page the user came from. `showTopic(null)` shows
  // Help home.
  const showTopic = useCallback((topic, anchor = null) => {
    setState((current) => ({ ...current, topic: topic ?? null, anchor: topic ? anchor ?? null : null, context: null, request: current.request + 1, entry: "push" }));
  }, []);

  // The Help screen's commit of what it shows: a resolved `context`, or a correction when the
  // state names a topic or section that does not exist (a stale address). Not a navigation.
  const settle = useCallback((topic, anchor = null) => {
    setState((current) => {
      if (current.context) return { ...current, topic: topic ?? null, anchor: anchor ?? null, context: null };
      if (current.topic === (topic ?? null) && current.anchor === (anchor ?? null)) return current;
      return { ...current, topic: topic ?? null, anchor: anchor ?? null, entry: "replace" };
    });
  }, []);

  return useMemo(
    () => ({ ...state, openHome, openFor, showTopic, settle }),
    [state, openHome, openFor, showTopic, settle],
  );
}

// Mirrors Help to the browser address (SW-7492, E11). While `open`, the address carries the
// shown topic and section: a new topic pushes a history entry, a section inside the same topic
// replaces it. Leaving Help clears the hash. Back/forward (and an edited address) arrive as
// `popstate`: a help address shows that topic, calling `onOpen` first when Help is closed; any
// other address while Help is open calls `onLeave`. Only Help touches the address.
export function useHelpAddress(help, { open, onOpen, onLeave }) {
  const { topic, anchor, context, entry, showTopic } = help;
  const latest = useRef({});
  latest.current = { open, onOpen, onLeave, showTopic };

  useEffect(() => {
    const { location, history } = window;
    const current = readHelpAddress(location.hash);
    if (!open) {
      if (current) history.replaceState(history.state, "", location.pathname + location.search);
      return;
    }
    if (context || (current && current.topic === topic && current.anchor === anchor)) return;
    const replace = current && (entry === "replace" || current.topic === topic);
    history[replace ? "replaceState" : "pushState"](history.state, "", helpAddress(topic, anchor));
  }, [open, topic, anchor, context, entry]);

  useEffect(() => {
    const arrive = () => {
      const address = readHelpAddress(window.location.hash);
      const { open: isOpen, onOpen: openHelp, onLeave: leaveHelp, showTopic: show } = latest.current;
      if (address) {
        show(address.topic, address.anchor);
        if (!isOpen) openHelp();
      } else if (isOpen) {
        leaveHelp();
      }
    };
    window.addEventListener("popstate", arrive);
    return () => window.removeEventListener("popstate", arrive);
  }, []);
}
