import React, { useState } from "react";
import { promptGuides } from "virtual:prompt-guides";
import { PromptGuideModal } from "../components/PromptGuideModal.jsx";

// The "Prompt Guides" help topic's list (SW-7494): every guide in apps/web/public/prompt-guides,
// generated at build time from the model manifests (promptGuideIndex.js). A guide opens in the
// shared PromptGuideModal, so the studios and Help render guides with one component, and the
// text is fetched from the app's own /prompt-guides/ files exactly as the studios do.
export function PromptGuideList() {
  const [open, setOpen] = useState(null);
  return (
    <>
      <ul aria-label="Prompt guides" className="help-guide-list">
        {promptGuides.map((guide) => (
          <li key={guide.path}>
            <button className="link-button" onClick={() => setOpen(guide)} type="button">
              {guide.title}
            </button>
            {guide.models.length ? <span className="muted"> {guide.models.join(", ")}</span> : null}
          </li>
        ))}
      </ul>
      {open ? <PromptGuideModal guide={open} help={false} onClose={() => setOpen(null)} /> : null}
    </>
  );
}
