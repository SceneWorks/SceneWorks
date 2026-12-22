import React, { useRef, useState } from "react";

// The expanded half of ContinueTrainingAction, loaded when its button is clicked.
export function ContinueTrainingForm({ initialSteps, job, onClose, onContinue }) {
  const [additionalSteps, setAdditionalSteps] = useState("1000");
  const [submitting, setSubmitting] = useState(false);
  const pending = useRef(false);
  const [error, setError] = useState("");
  const additional = Number(additionalSteps);
  const total = initialSteps + additional;
  const valid = additionalSteps.trim() !== "" && Number.isSafeInteger(additional) && additional > 0 && total <= 4294967295;

  async function submit(event) {
    event.preventDefault();
    if (!valid || pending.current) return;
    pending.current = true;
    setSubmitting(true);
    setError("");
    try {
      const result = await onContinue(job, additional);
      if (result) onClose();
    } catch (cause) {
      setError(cause.message || "Could not continue training.");
    } finally {
      pending.current = false;
      setSubmitting(false);
    }
  }

  return (
    <form className="training-continue-form" onSubmit={submit} aria-label="Continue training">
      <label>
        Additional steps
        <input type="number" min="1" step="1" value={additionalSteps} disabled={submitting}
          onChange={(event) => setAdditionalSteps(event.target.value)} />
      </label>
      <p>{valid ? `${initialSteps.toLocaleString()} → ${total.toLocaleString()} total steps` : "Enter a positive whole number of additional steps."}</p>
      <p>A new linked run preserves the original LoRA. The learning-rate schedule uses the extended total.</p>
      {error ? <p role="alert">{error}</p> : null}
      <button className="primary-action" type="submit" disabled={!valid || submitting}>
        {submitting ? "Queuing…" : "Start continued run"}
      </button>
      <button className="secondary-action" type="button" disabled={submitting} onClick={onClose}>Cancel</button>
    </form>
  );
}
