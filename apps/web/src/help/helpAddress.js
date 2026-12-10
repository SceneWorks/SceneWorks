// The browser address of Help (SW-7492, E11): `#help`, `#help/<topic>` or
// `#help/<topic>/<anchor>` (written by helpContext.js helpHref). Only Help uses the address; no
// other page has URL routing. In the initial bundle (App reads the address at load and on
// back/forward): keep it tiny.

// `location.hash` -> `{ topic, anchor }` (null when absent), or null when it is not a help
// address. Browsers percent-encode non-ASCII anchors, so the address is decoded first.
export function readHelpAddress(hash) {
  try {
    const match = /^#help(?:\/([^/]+)(?:\/([^/]+))?)?\/?$/.exec(decodeURIComponent(hash));
    return match && { topic: match[1] ?? null, anchor: match[2] ?? null };
  } catch {
    return null;
  }
}

// Drop a help address from the current entry, keeping the page's path and query: for
// back/forward onto a help address that the page leave guard then refused (useHelpHistory).
// Leaving Help by navigation pushes a new entry instead (HelpScreen), keeping the topic's own.
export function clearHelpAddress() {
  const { location, history } = window;
  if (readHelpAddress(location.hash)) history.replaceState(history.state, "", location.pathname + location.search);
}
