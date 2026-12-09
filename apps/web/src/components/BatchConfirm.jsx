import React, { useEffect, useRef } from "react";

// The render-cap confirmation every batch shows before queueing a large run (Image Studio's batch,
// and the Batch Roulette runs of the other studios, PromptBatchStatus). Focus moves to it when it
// opens (SW-7479), so a keyboard or screen-reader user lands on the question, not on the control
// that has just gone.
export function BatchConfirm({ children, confirmClassName = "batch-btn", confirmLabel, onConfirm, onCancel }) {
  const ref = useRef(null);
  useEffect(() => ref.current?.focus(), []);
  return (
    <div aria-label="Confirm a large batch" className="batch-confirm" ref={ref} role="alertdialog" tabIndex={-1}>
      <span>{children}</span>
      <button className={confirmClassName} onClick={onConfirm} type="button">{confirmLabel}</button>
      <button className="batch-btn ghost" onClick={onCancel} type="button">Cancel</button>
    </div>
  );
}
