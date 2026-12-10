import { useContext, useEffect } from "react";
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
// The report is a ref write in the shell (no state, no re-render), it is replaced when a
// value changes, and it is withdrawn on unmount, so a stale sub-view never reaches the next
// page. The shell also ignores a report whose mode and page are not the current ones.
// Several components of one page may each report some facets with the same declaration.
export function useHelpSubView(declaration, facets) {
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
    if (!actions?.report || !declaration) return undefined;
    return actions.report(declaration, JSON.parse(key));
  }, [actions, declaration, key]);
}
