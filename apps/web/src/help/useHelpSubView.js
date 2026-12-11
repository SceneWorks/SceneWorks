import { useContext, useEffect, useState } from "react";
import { HelpActionsContext } from "./helpActions.js";

// A page reports its active sub-view to the help icon (SW-7493).
//
//   import { settingsHelp } from "./settings/settings.help.js";
//   useHelpSubView(settingsHelp, { tab: activeTab });
//
// `declaration` is the page's static sub-view declaration from a sibling `*.help.js` file:
// `{ mode, page, facets: { <facet>: [<value>, ...] } }`, facets most specific first. `facets`
// maps facet -> the current value (null or undefined: none active). Values the declaration
// does not list are not reported, so a topic can only claim a sub-view a page declares.
//
// The report is an entry in the shell's `reports` Set (no state, no re-render). A changed value
// replaces the entry, and unmount removes it, so a stale sub-view never reaches the next page.
// Several components of one page may each report facets with the same declaration; when two
// give the same facet different values, the most recent report wins (a development warning
// names the conflict).
//
// `kept` (optional) is page state Back hands back but Help does not resolve, such as the document
// a page has open; the page reads it with useRestoredSubView(declaration) (no facet).
export function useHelpSubView(declaration, facets, kept = null) {
  const actions = useContext(HelpActionsContext);
  const declared = declaration?.facets ?? {};
  const active = {};
  const undeclared = [];
  for (const [facet, values] of Object.entries(declared)) {
    const value = facets?.[facet];
    if (value == null) continue;
    if (values.includes(String(value))) active[facet] = String(value);
    else undeclared.push(`${facet}=${value}`);
  }
  for (const facet of Object.keys(facets ?? {})) {
    if (!Object.hasOwn(declared, facet)) undeclared.push(`facet ${facet}`);
  }
  const key = JSON.stringify(active);
  const missing = undeclared.join(", ");

  useEffect(() => {
    if (missing && import.meta.env?.DEV) {
      console.warn(`useHelpSubView: ${declaration.mode}:${declaration.page} is not declared for ${missing}; add it to the page's *.help.js file`);
    }
  }, [declaration, missing]);

  useEffect(() => {
    const reports = actions?.reports;
    if (!reports || !declaration) return undefined;
    const entry = { declaration, facets: JSON.parse(key), kept };
    if (import.meta.env?.DEV) warnOnConflict(reports, entry);
    reports.add(entry);
    return () => { reports.delete(entry); };
  }, [actions, declaration, key, kept]);
}

// The value `facet` had when Help opened over this page, or null (E4). Help replaces the page, so
// a page whose tab or mode is component state starts over when Back returns to it; it reads this
// as that state's initial value instead:
//
//   const restoredTab = useRestoredSubView(settingsHelp, "tab");
//   const [tab, setTab] = useState(restoredTab ?? "appearance");
//
// A non-null value is the user's own choice: a page that follows loading data until the user
// picks (a "chosen" or "engaged" flag, an effect that resets on load) seeds that flag from it,
// or the page hydrating after mount overwrites the restored value.
//
// Only for lasting view state (tabs, modes). A dialog, sheet or open panel stays closed: Back
// returns to the page, not to an overlay the user was in when they asked for help. A value is used
// once, so a part of the page that mounts again later starts as usual.
//
// Without a facet, returns the page's `kept` state (useHelpSubView), or null.
export function useRestoredSubView(declaration, facet = null) {
  const actions = useContext(HelpActionsContext);
  const { mode, page } = declaration;
  const id = `${mode}:${page}:${facet ?? ""}`;
  const [restored] = useState(() => {
    const returning = actions?.returning?.current;
    if (!returning || returning.used.has(id)) return null;
    const read = (entry) => (facet == null ? entry.kept : entry.facets[facet]);
    // For one facet, the most recent report wins, as for the help icon (reportedSubViews).
    const found = returning.reports
      .findLast((entry) => entry.declaration.mode === mode && entry.declaration.page === page && read(entry) != null);
    const value = found ? read(found) : null;
    return value != null && (facet == null || declaration.facets?.[facet]?.includes(value)) ? value : null;
  });
  useEffect(() => {
    if (restored != null) actions?.returning?.current?.used.add(id);
  }, [actions, id, restored]);
  return restored;
}

function warnOnConflict(reports, entry) {
  const { mode, page } = entry.declaration;
  for (const other of reports) {
    if (other.declaration.mode !== mode || other.declaration.page !== page) continue;
    for (const [facet, value] of Object.entries(entry.facets)) {
      if (other.facets[facet] != null && other.facets[facet] !== value) {
        console.warn(`useHelpSubView: two components of ${mode}:${page} report ${facet}=${other.facets[facet]} and ${facet}=${value}; the most recent report (${value}) wins`);
      }
    }
  }
}

// The Help screen's side: the sub-views reported for `{ mode, page, reports }` (a copy of a
// shell's reports taken when the help icon was pressed), most specific first, ready for
// resolveHelpTarget. Reports for another mode or page are ignored; for one facet, the most
// recent report wins.
export function reportedSubViews({ mode, page, reports = [] } = {}) {
  const matching = [...reports].filter(({ declaration }) => declaration.mode === mode && declaration.page === page);
  if (!matching.length) return [];
  const facets = Object.assign({}, ...matching.map((entry) => entry.facets));
  return Object.keys(matching[0].declaration.facets)
    .filter((facet) => facets[facet] != null)
    .map((facet) => `${facet}=${facets[facet]}`);
}
