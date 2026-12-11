import { fetchPromptGuide } from "../promptGuides.js";
import React, { useEffect, useState } from "react";
import { Modal } from "./Modal.jsx";
import { Markdown } from "./Markdown.jsx";
import { safeExternalUrl } from "../urls.js";

// Fetches a model's static Markdown prompt guide (served from /public/prompt-guides)
// and renders it inside the shared Modal. `guide` is the resolved metadata
// ({ title, path, sources? }); callers pass a generic fallback when the selected
// model declares none.
export function PromptGuideModal({ guide, modelName, onClose, help = true }) {
  const [state, setState] = useState({ status: "loading", content: "" });

  useEffect(() => {
    let active = true;
    const controller = new AbortController();
    setState({ status: "loading", content: "" });
    fetchPromptGuide(guide.path, controller.signal)
      .then((text) => {
        if (active) setState({ status: "ready", content: text });
      })
      .catch(() => {
        if (active) setState({ status: "error", content: "" });
      });
    return () => {
      active = false;
      controller.abort();
    };
  }, [guide.path]);

  // `sources` come from the model manifest (`ui.promptGuide.sources`), so gate
  // every URL through the shared scheme check (sc-8881) and drop any source
  // whose link is not a safe http(s) external before rendering it as a link.
  const safeSources = (guide.sources ?? [])
    .map((source) => ({ label: source.label, href: safeExternalUrl(source.url) }))
    .filter((source) => source.href);

  return (
    <Modal className="prompt-guide-modal" help={help} labelledBy="prompt-guide-title" onClose={onClose}>
      <header className="prompt-guide-head">
        <div>
          <p className="eyebrow">{modelName ? `${modelName} · Prompt guide` : "Prompt guide"}</p>
          <h2 id="prompt-guide-title">{guide.title}</h2>
        </div>
        <button className="modal-close" onClick={onClose} type="button">
          Close
        </button>
      </header>

      <div className="prompt-guide-body">
        {state.status === "loading" ? <p className="prompt-guide-status">Loading guide…</p> : null}
        {state.status === "error" ? (
          <p className="prompt-guide-status">This guide could not be loaded. Please try again.</p>
        ) : null}
        {state.status === "ready" ? <Markdown content={state.content} /> : null}
      </div>

      {safeSources.length ? (
        <footer className="prompt-guide-sources">
          <span>Sources:</span>
          {safeSources.map((source) => (
            <a key={source.href} href={source.href} target="_blank" rel="noopener noreferrer">
              {source.label}
            </a>
          ))}
        </footer>
      ) : null}
    </Modal>
  );
}
