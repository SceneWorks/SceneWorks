// The browser address of a help topic (SW-7492, E11): `#help`, `#help/<topic>` or
// `#help/<topic>/<anchor>`. Only Help uses the address; no other page has URL routing.
// In the initial bundle (App reads the address at load): keep it tiny.

export function helpAddress(topic, anchor) {
  return `#help${topic ? `/${topic}${anchor ? `/${anchor}` : ""}` : ""}`;
}

// `location.hash` -> `{ topic, anchor }` (null when absent), or null when it is not a help
// address. Browsers percent-encode non-ASCII anchors, so the parts are decoded.
export function readHelpAddress(hash) {
  const match = /^#help(?:\/([^/]+)(?:\/([^/]+))?)?\/?$/.exec(String(hash ?? ""));
  if (!match) return null;
  try {
    return { topic: match[1] ? decodeURIComponent(match[1]) : null, anchor: match[1] && match[2] ? decodeURIComponent(match[2]) : null };
  } catch {
    return null;
  }
}
