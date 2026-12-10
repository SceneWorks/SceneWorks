import { createContext, useCallback, useMemo, useRef } from "react";

// The link between a shell and the pages inside it (SW-7493). Each shell (App for Advanced,
// SimpleShell for Simple) provides one HelpActionsContext value:
//
//   openTopic(topic, anchor)   open Help at a topic section from a HelpLink, through the
//                              shell's own navigation (page leave guard in Advanced), with
//                              the current page as the Back origin
//   report(declaration, facets)  record a page's active sub-view (useHelpSubView); returns
//                              the function that withdraws it
//
// The value never changes after the first render, so a HelpLink or a reporting page never
// re-renders because of it, and reporting writes a ref, not state. This module is in the
// initial bundle: keep it free of topic content.

export const HelpActionsContext = createContext(null);

// Shell side. `openTopic` may change every render; the context value calls the latest one.
// Returns `{ actions, subViewsFor }`: `actions` is the context value, and
// `subViewsFor(mode, page)` is what the help icon passes to resolveHelpTarget as `subView`.
export function useHelpShell(openTopic) {
  const openTopicRef = useRef(openTopic);
  openTopicRef.current = openTopic;
  const reportsRef = useRef(new Set());

  const actions = useMemo(() => ({
    openTopic: (topic, anchor = null) => openTopicRef.current(topic, anchor),
    report: (declaration, facets) => {
      const entry = { declaration, facets };
      reportsRef.current.add(entry);
      return () => { reportsRef.current.delete(entry); };
    },
  }), []);

  const subViewsFor = useCallback((mode, page) => {
    const reports = [...reportsRef.current].filter(({ declaration }) => declaration.mode === mode && declaration.page === page);
    if (!reports.length) return [];
    const facets = Object.assign({}, ...reports.map((entry) => entry.facets));
    // The declaration lists facets most specific first; that is the resolution order.
    return Object.keys(reports[0].declaration.facets)
      .filter((facet) => facets[facet] != null)
      .map((facet) => `${facet}=${facets[facet]}`);
  }, []);

  return useMemo(() => ({ actions, subViewsFor }), [actions, subViewsFor]);
}
