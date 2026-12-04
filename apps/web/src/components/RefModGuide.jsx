import React, { useEffect, useId, useRef, useState } from "react";
import { Modal } from "./Modal.jsx";
import { Markdown } from "./Markdown.jsx";

// The RefMod user guide (docs/refmods.md) as in-app help (SW-6062). The document ships with the app
// (the `virtual:refmod-guide` module, loaded on first open) so help works offline, like the Film
// Editor's guides. A `RefModGuideLink` opens it at a section — named by the slug of an `##` or
// `###` heading, exactly as the document's own anchors spell it — and links between sections stay
// inside the dialog; links to other documents open on GitHub.

const DOCS_URL = "https://github.com/SceneWorks/SceneWorks/blob/main/docs/";

// GitHub's heading anchor: lowercase, punctuation dropped, spaces to hyphens.
export function guideSlug(text) {
  return String(text)
    .trim()
    .toLowerCase()
    .replace(/[^\p{L}\p{N}\s-]/gu, "")
    .replace(/\s/g, "-");
}

// The guide split at its `##` headings: [{ slug, title, content, anchors }], where `anchors` are
// the slugs of the section's own heading and every `###` inside it. The preamble before the first
// `##` is the "Overview" section.
export function guideSections(markdown) {
  const sections = [];
  let current = { slug: "overview", title: "Overview", lines: [], anchors: ["overview"] };
  let fenced = false;
  for (const line of String(markdown).split("\n")) {
    if (/^```/.test(line)) fenced = !fenced;
    const h2 = !fenced && /^##\s+(.*)$/.exec(line);
    if (h2) {
      sections.push(current);
      const slug = guideSlug(h2[1]);
      current = { slug, title: h2[1].trim(), lines: [line], anchors: [slug] };
      continue;
    }
    const h3 = !fenced && /^###\s+(.*)$/.exec(line);
    if (h3) current.anchors.push(guideSlug(h3[1]));
    current.lines.push(line);
  }
  sections.push(current);
  return sections
    .filter((section) => section.lines.some((line) => line.trim()))
    .map(({ lines, ...section }) => ({ ...section, content: lines.join("\n") }));
}

// Cross-document links point at GitHub; in-guide anchors stay as `#slug` for the dialog.
function guideLinks(content) {
  return content.replace(/\]\(([^)\s#]+\.md)(#[^)\s]*)?\)/g, (_, path, hash = "") => `](${DOCS_URL}${path}${hash})`);
}

let guidePromise = null;
function loadGuide() {
  guidePromise ??= import("virtual:refmod-guide").then((module) => guideSections(module.refModGuide));
  return guidePromise;
}

function RefModGuideDialog({ anchor, onClose }) {
  const titleId = useId();
  const bodyRef = useRef(null);
  const [sections, setSections] = useState(null);
  const [error, setError] = useState("");
  const [target, setTarget] = useState(anchor);
  useEffect(() => {
    let live = true;
    loadGuide()
      .then((loaded) => live && setSections(loaded))
      .catch(() => live && setError("Couldn't load the RefMod guide."));
    return () => {
      live = false;
    };
  }, []);
  const section = sections?.find((item) => item.anchors.includes(target)) ?? sections?.[0];
  // Bring a `###` target into view inside its section.
  useEffect(() => {
    if (!section || target === section.slug) return;
    const heading = [...(bodyRef.current?.querySelectorAll("h3") ?? [])].find(
      (node) => guideSlug(node.textContent) === target,
    );
    heading?.scrollIntoView?.({ block: "start" });
  }, [section, target]);
  return (
    <Modal className="prompt-guide-modal editor-guides-modal" labelledBy={titleId} onClose={onClose}>
      <header className="prompt-guide-head">
        <div>
          <p className="eyebrow">MiniMax-H3</p>
          <h2 id={titleId}>RefMod guide</h2>
        </div>
        <button className="modal-close" onClick={onClose} type="button">
          Close
        </button>
      </header>
      <nav className="editor-guides-nav" aria-label="RefMod guide sections">
        {(sections ?? []).map((item) => (
          <button aria-pressed={item === section} key={item.slug} onClick={() => setTarget(item.slug)} type="button">
            {item.title}
          </button>
        ))}
      </nav>
      <div
        className="prompt-guide-body"
        key={section?.slug ?? "loading"}
        onClick={(event) => {
          const href = event.target.closest?.("a")?.getAttribute("href") ?? "";
          if (href.startsWith("#")) {
            event.preventDefault();
            setTarget(href.slice(1));
          }
        }}
        ref={bodyRef}
      >
        {error ? <p className="inline-warning">{error}</p> : null}
        {section ? <Markdown content={guideLinks(section.content)} /> : error ? null : <p className="muted">Loading the guide…</p>}
      </div>
    </Modal>
  );
}

// A "Guide" link that opens the RefMod guide at `section` (a heading slug of docs/refmods.md).
export function RefModGuideLink({ section, children = "Guide" }) {
  const [open, setOpen] = useState(false);
  return (
    <>
      <button
        aria-haspopup="dialog"
        className="link-button refmod-guide-link"
        data-guide-section={section}
        onClick={() => setOpen(true)}
        type="button"
      >
        {children}
      </button>
      {/* The guide can open over another dialog (the RefMod library): its keys stay its own, so Escape
          closes only the guide. */}
      {open ? (
        <span onKeyDown={(event) => event.stopPropagation()}>
          <RefModGuideDialog anchor={section} onClose={() => setOpen(false)} />
        </span>
      ) : null}
    </>
  );
}
