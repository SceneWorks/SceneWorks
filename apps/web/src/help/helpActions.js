import { createContext, useMemo, useRef } from "react";

// The link between a shell and the pages inside it (SW-7493). Each shell (App for Advanced,
// SimpleShell for Simple) provides one HelpActionsContext value, `{ open, reports }`:
//
//   open(target)  open Help through the shell's own navigation (the Advanced page leave guard),
//                 with the current page as the Back origin. `target` is a HelpLink's
//                 `{ topic, anchor }`; without one (the help icon) Help resolves the page and
//                 the sub-views in `reports`.
//   reports       the sub-views mounted components report (useHelpSubView adds and removes
//                 entries). The shell hands a copy to Help, which does the resolving.
//
// The value never changes, so nothing re-renders because of it, and a report is a Set write,
// not state. This module is in the initial bundle: keep it tiny; logic belongs in the lazy
// Help chunk (useHelpSubView.js, HelpScreen.jsx).

export const HelpActionsContext = createContext(null);

// Shell side. `open` may change every render; the value always calls the latest one.
export function useHelpActions(open) {
  const latest = useRef(open);
  latest.current = open;
  return useMemo(() => ({ open: (target) => latest.current(target), reports: new Set() }), []);
}
