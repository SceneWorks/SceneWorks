import React from "react";

import { Modal } from "../../components/Modal.jsx";

// Small dialogs behind the Data Sets header menus (SW-7467). Each holds a control that used to sit
// inline in the panel — the move destination and the ordered-rename prefix — and keeps that control's
// disabled rules unchanged.

// ⋯ Dataset options → Move to workspace…. The panel's owner confirms and runs the move; a declined or
// failed move leaves this open, and a successful one closes it when the editor clears.
export function DatasetMoveDialog({ dataset, destinationWorkspaces = [], dirty, busy, moving, onMove, onClose }) {
  const [destination, setDestination] = React.useState("");
  // The panel's own error banner sits under this modal's backdrop, so the dialog shows the failure of
  // the move it started: `onMove` resolves with that failure's message, and with nothing when the move
  // succeeded or the confirm was declined. An error the panel already held at open is not this
  // dialog's, so it never shows here; choosing another destination clears the one that did.
  const [moveError, setMoveError] = React.useState("");
  const chosen = destinationWorkspaces.some((workspace) => workspace.id === destination);
  async function move() {
    setMoveError("");
    const failure = await onMove(destination);
    if (failure) setMoveError(failure);
  }
  return (
    <Modal className="dataset-caption-modal dataset-small-modal" labelledBy="dataset-move-title" onClose={onClose}>
      <header className="dataset-caption-head">
        <div>
          <p className="eyebrow">Dataset options</p>
          <h2 id="dataset-move-title">Move to workspace</h2>
        </div>
        <button className="modal-close" onClick={onClose} type="button">
          Close
        </button>
      </header>
      <div className="dataset-caption-body">
        <p className="dataset-parquet-copy">
          Moves “{dataset.name}” with its images, captions and analysis data. Its character association is cleared.
        </p>
        <label>
          Destination workspace
          <select
            aria-label="Destination workspace"
            disabled={moving || busy || dirty}
            onChange={(event) => {
              setDestination(event.target.value);
              setMoveError("");
            }}
            value={destination}
          >
            <option value="">Choose a workspace…</option>
            {destinationWorkspaces.map((workspace) => (
              <option key={workspace.id} value={workspace.id}>{workspace.name}</option>
            ))}
          </select>
        </label>
        {dirty ? <p className="inline-warning">Save or discard changes before moving.</p> : null}
        {moveError ? <p className="inline-warning" role="alert">{moveError}</p> : null}
      </div>
      <footer className="dataset-caption-footer">
        <button className="secondary-action" onClick={onClose} type="button">
          Cancel
        </button>
        <button
          className="primary-action"
          disabled={!chosen || dirty || moving || busy}
          onClick={move}
          title={dirty ? "Save or discard changes before moving" : "Move this dataset to another workspace"}
          type="button"
        >
          {moving ? "Moving…" : "Move dataset"}
        </button>
      </footer>
    </Modal>
  );
}

// Tools → Rename files in order…. The name prefix lives here now; Apply runs the same ordered rename
// the toolbar used to, and the dialog closes once it finishes (errors land in the panel's banner).
export function DatasetRenameFilesDialog({ prefix, onPrefixChange, renaming, disabled, onApply, onClose }) {
  async function apply() {
    await onApply();
    onClose();
  }
  return (
    <Modal className="dataset-caption-modal dataset-small-modal" labelledBy="dataset-rename-files-title" onClose={onClose}>
      <header className="dataset-caption-head">
        <div>
          <p className="eyebrow">Tools</p>
          <h2 id="dataset-rename-files-title">Rename files in order</h2>
        </div>
        <button className="modal-close" disabled={renaming} onClick={onClose} type="button">
          Close
        </button>
      </header>
      <div className="dataset-caption-body">
        <label>
          Name prefix
          <input
            className="dataset-prefix-input"
            onChange={(event) => onPrefixChange(event.target.value)}
            placeholder="item"
            value={prefix}
          />
        </label>
        <p className="dataset-parquet-hint">
          Saves the dataset, then renames every file in grid order as {prefix || "prefix"}_0001,{" "}
          {prefix || "prefix"}_0002 and so on. An empty prefix uses the dataset name.
        </p>
      </div>
      <footer className="dataset-caption-footer">
        <button className="secondary-action" disabled={renaming} onClick={onClose} type="button">
          Cancel
        </button>
        <button className="primary-action" disabled={disabled} onClick={apply} type="button">
          {renaming ? "Renaming…" : "Apply ordered names"}
        </button>
      </footer>
    </Modal>
  );
}
