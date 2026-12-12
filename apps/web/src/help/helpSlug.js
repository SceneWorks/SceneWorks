// The one heading-anchor rule for in-app help (SW-7491). The help renderer, the context
// resolver, the build-time topic validator (vite-plugin-editor-guides.js) and the integrity
// test all call these, so an anchor that validates is an anchor that renders.
//
// The slug follows GitHub's heading anchors, so a link that works in the app also works when
// the same Markdown file is read on GitHub: lowercase, punctuation dropped, each space a hyphen.

export function helpSlug(text) {
  return String(text)
    .trim()
    .toLowerCase()
    .replace(/[^\p{L}\p{N}\s-]/gu, "")
    .replace(/\s/g, "-");
}

// A heading's anchor: the slug of its visible text. Inline links keep only their label, so
// `## Use [LoRAs](help:loras)` anchors as `use-loras`.
export function headingAnchor(headingText) {
  return helpSlug(String(headingText).replace(/\[([^\]]*)\]\([^)]*\)/g, "$1"));
}

// The DOM id the Help page gives a heading with this anchor. Prefixed so a topic heading can
// never collide with an id elsewhere in the app.
export function helpAnchorId(anchor) {
  return `help-${anchor}`;
}
