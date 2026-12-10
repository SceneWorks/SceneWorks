import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { clearHelpAddress, readHelpAddress } from "./helpAddress.js";

// Help navigation state (SW-7491). App owns one instance and hands it to both shells, so the
// open topic, its section and the page to return to survive a remount of the Help screen. The
// Help screen mirrors them to the browser address (`#help/<topic>/<anchor>`, SW-7492).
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
//
// This module is in the initial bundle: keep it free of topic content.

const HOME = Object.freeze({ topic: null, anchor: null, context: null, origin: null, request: 0 });

// `start` is `{ topic, anchor }` from the address the app loaded at (readHelpAddress), or null.
export function useHelpNavigation(start) {
  const [state, setState] = useState(() => ({ ...HOME, ...start }));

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
    setState((current) => ({ ...current, topic: topic ?? null, anchor: topic ? anchor ?? null : null, context: null, request: current.request + 1 }));
  }, []);

  // The Help screen's commit of a resolved `context`; not a new navigation.
  const settle = useCallback((topic, anchor = null) => {
    setState((current) => (current.context ? { ...current, topic: topic ?? null, anchor: anchor ?? null, context: null } : current));
  }, []);

  return useMemo(
    () => ({ ...state, openHome, openFor, showTopic, settle }),
    [state, openHome, openFor, showTopic, settle],
  );
}

// Back/forward (and an edited address) while the app runs (SW-7492, E11). A help address
// shows that topic, calling `onOpen` first when Help is closed (the address is dropped again if
// the page leave guard refuses); any other address while Help is open calls `onLeave`. The Help
// screen writes the address itself (HelpScreen.jsx), so this is all the initial bundle carries.
export function useHelpHistory(showTopic, { open, onOpen, onLeave }) {
  const latest = useRef();
  latest.current = { open, onOpen, onLeave };
  useEffect(() => {
    const arrive = () => {
      const address = readHelpAddress(window.location.hash);
      const { open: isOpen, onOpen: openHelp, onLeave: leaveHelp } = latest.current;
      if (address) {
        showTopic(address.topic, address.anchor);
        if (!isOpen) Promise.resolve(openHelp()).then((opened) => opened === false && clearHelpAddress());
      } else if (isOpen) {
        leaveHelp();
      }
    };
    window.addEventListener("popstate", arrive);
    return () => window.removeEventListener("popstate", arrive);
  }, [showTopic]);
  // Leaving Help for a page pushes an entry without the hash, so the last topic keeps its own
  // entry and Back returns to it. (Leaving by Back lands on an entry without one: no write.)
  // This follows Help closing, not the Help screen unmounting: a shell swap (desktop to phone
  // width or back) remounts the screen in the other shell with Help still open, and its history
  // must stay as it was.
  const wasOpen = useRef(open);
  useEffect(() => {
    const left = wasOpen.current && !open;
    wasOpen.current = open;
    const { history, location } = window;
    if (left && readHelpAddress(location.hash)) history.pushState(null, "", location.pathname + location.search);
  }, [open]);
}
