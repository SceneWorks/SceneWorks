import React from "react";

// sc-24815: the offer itself. An inline panel rather than a modal — a run finishing
// while the user works elsewhere must not steal the screen, and the question waits in
// Training Studio until it is answered. Names both halves of the link so the user is
// never accepting something they cannot identify.
export function TrainedLoraOfferCard({ attaching, error, offer, onAccept, onDecline }) {
  return (
    <section aria-label="Attach trained LoRA" className="trained-lora-offer">
      <div className="trained-lora-offer-copy" role="status">
        <p className="eyebrow">Training complete</p>
        <h3>
          Attach &ldquo;{offer.loraName}&rdquo; to {offer.characterName}?
        </h3>
        <span>
          The adapter is already in your LoRA library. Attaching it links it to {offer.characterName}, so
          Character Studio's test images use it. In Image Studio and Video Studio, add it in the LoRA picker.
        </span>
        {error ? <span className="trained-lora-offer-error">{error}</span> : null}
      </div>
      <div className="trained-lora-offer-actions">
        <button className="primary-action" disabled={attaching} onClick={onAccept} type="button">
          {attaching ? "Attaching…" : `Attach to ${offer.characterName}`}
        </button>
        <button className="secondary-action" disabled={attaching} onClick={onDecline} type="button">
          Not now
        </button>
      </div>
    </section>
  );
}
