import React, { useEffect, useRef, useState } from "react";
import { readAccessToken } from "../../accessToken.js";
import { promptBuildsApi } from "../../api/promptBuildsResources.js";
import { appConfirm } from "../../appConfirm.jsx";
import { Icon } from "../../components/Icons.jsx";
import { Modal } from "../../components/Modal.jsx";
import { errorMessage } from "../../errorMessage.js";
import { hasUnreturnedWork, normalizeBuild } from "./buildState.js";
import { storedBuildNotice } from "./persistence.js";
import { MAX_SAVED_BUILD_NAME_LENGTH, savedBuildSummary } from "./savedBuildSummary.js";
import "./SavedBuildsDialog.css";

// SW-7477 (E20): Save build and Load build, and the notice that says what a restored or loaded
// build came back with. Saved builds are one global list, also managed in the Preset Manager.
// The dialogs open from `SavedBuildsControls` in the builder header, which keeps their key events
// from reaching the builder (see there).

export const REPLACE_BUILD_CONFIRM = Object.freeze({
  title: "Replace the current build?",
  message: "Loading a saved build replaces your current picks, step text, pins and Roulette states.",
  confirmLabel: "Load and replace",
  cancelLabel: "Keep current build",
  tone: "danger",
});

export function SaveBuildDialog({ build, onSaved, onClose }) {
  const [name, setName] = useState("");
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState("");
  const inputRef = useRef(null);
  // The dialog takes focus as it opens; the name field is where typing goes.
  useEffect(() => inputRef.current?.focus(), []);

  const submit = async (event) => {
    event.preventDefault();
    const trimmed = name.trim();
    if (!trimmed) {
      setError("Name this build to save it.");
      return;
    }
    setSaving(true);
    setError("");
    try {
      const entry = await promptBuildsApi.create(readAccessToken(), { name: trimmed, build });
      onSaved(entry ?? { name: trimmed, build });
    } catch (err) {
      setError(errorMessage(err, "Could not save this build."));
      setSaving(false);
    }
  };

  return (
    <Modal className="discard-confirm-modal prompt-builder-builds-dialog" help="prompt-builder#save-build-and-load-build" labelledBy="prompt-builder-save-title" onClose={onClose}>
      <form className="prompt-builder-builds-form" onSubmit={submit}>
        <h2 className="discard-confirm-title" id="prompt-builder-save-title">Save build</h2>
        <p className="discard-confirm-body">
          Saves the picks, step text, subject variant, pins and Roulette states. Load it again from
          any studio&apos;s Prompt Builder; rename or delete it in the Preset Manager.
        </p>
        <label className="prompt-builder-builds-name">
          Name
          <input
            maxLength={MAX_SAVED_BUILD_NAME_LENGTH}
            onChange={(event) => {
              setName(event.target.value);
              setError("");
            }}
            ref={inputRef}
            type="text"
            value={name}
          />
        </label>
        {error ? <p className="inline-warning" role="alert">{error}</p> : null}
        <div className="discard-confirm-actions">
          <button onClick={onClose} type="button">Cancel</button>
          <button className="primary-action" disabled={saving} type="submit">
            {saving ? "Saving…" : "Save build"}
          </button>
        </div>
      </form>
    </Modal>
  );
}

// `onLoad({ entry, restored })` receives the saved build and its `normalizeBuild` result. A build
// this version cannot read is refused here rather than loaded as an empty build.
export function LoadBuildDialog({ catalog, currentBuild, onLoad, onClose }) {
  const [list, setList] = useState({ status: "loading", builds: [], error: "" });
  const [loadError, setLoadError] = useState("");
  useEffect(() => {
    const controller = new AbortController();
    promptBuildsApi.list(readAccessToken(), { signal: controller.signal })
      .then((builds) => setList({ status: "ready", builds: Array.isArray(builds) ? builds : [], error: "" }))
      .catch((err) => {
        if (controller.signal.aborted) return;
        setList({ status: "error", builds: [], error: errorMessage(err, "Could not load saved builds.") });
      });
    return () => controller.abort();
  }, []);

  const load = async (entry) => {
    const restored = normalizeBuild(entry.build, catalog);
    if (restored.unreadable) {
      setLoadError(`"${entry.name}" could not be loaded. ${restored.unreadable}`);
      return;
    }
    if (hasUnreturnedWork(currentBuild) && !(await appConfirm(REPLACE_BUILD_CONFIRM))) return;
    onLoad({ entry, restored });
  };

  return (
    <Modal className="discard-confirm-modal prompt-builder-builds-dialog" help="prompt-builder#save-build-and-load-build" labelledBy="prompt-builder-load-title" onClose={onClose}>
      <h2 className="discard-confirm-title" id="prompt-builder-load-title">Load a saved build</h2>
      {list.status === "loading" ? <p className="discard-confirm-body" role="status">Loading saved builds…</p> : null}
      {list.status === "error" ? <p className="inline-warning" role="alert">{list.error}</p> : null}
      {list.status === "ready" && !list.builds.length ? (
        <p className="discard-confirm-body">No saved builds yet. Use Save build to keep the current one.</p>
      ) : null}
      {list.builds.length ? (
        <ul aria-label="Saved builds" className="prompt-builder-builds-list">
          {list.builds.map((entry) => (
            <li key={entry.id}>
              <span className="prompt-builder-builds-entry">
                <strong>{entry.name}</strong>
                <small>{savedBuildSummary(entry.build)}</small>
              </span>
              <button aria-label={`Load ${entry.name}`} className="secondary-action" onClick={() => load(entry)} type="button">
                Load
              </button>
            </li>
          ))}
        </ul>
      ) : null}
      {loadError ? <p className="inline-warning" role="alert">{loadError}</p> : null}
      <div className="discard-confirm-actions">
        <button onClick={onClose} type="button">Close</button>
      </div>
    </Modal>
  );
}

// The builder header's Save build and Load build buttons with their dialogs. The dialogs portal to
// <body>, but React still bubbles their events to this component's ancestors — the builder's own
// dialog, which closes on Esc and traps Tab — so the wrapper stops the key events that come from a
// dialog (outside this span in the DOM). Keys on the two buttons still reach the builder.
//
// `onSaved(entry, build)` runs after a save; `onLoad({ entry, restored })` after the user picked a
// build (and confirmed replacing unreturned work).
export function SavedBuildsControls({ build, catalog, onSaved, onLoad }) {
  const [open, setOpen] = useState(null);
  const close = () => setOpen(null);
  const keepDialogKeys = (event) => {
    if (!event.currentTarget.contains(event.target)) event.stopPropagation();
  };
  return (
    <span className="prompt-builder-builds" onKeyDown={keepDialogKeys}>
      <button className="secondary-action" onClick={() => setOpen("save")} type="button">
        <Icon.Save size={14} /> Save build
      </button>
      <button className="secondary-action" onClick={() => setOpen("load")} type="button">
        <Icon.Folder size={14} /> Load build
      </button>
      {open === "save" ? (
        <SaveBuildDialog
          build={build}
          onClose={close}
          onSaved={(entry) => {
            close();
            onSaved(entry, build);
          }}
        />
      ) : null}
      {open === "load" ? (
        <LoadBuildDialog
          catalog={catalog}
          currentBuild={build}
          onClose={close}
          onLoad={(loaded) => {
            close();
            onLoad(loaded);
          }}
        />
      ) : null}
    </span>
  );
}

/** The notice for a loaded build. */
export function loadedBuildNotice(entry, restored, catalog) {
  return storedBuildNotice(restored, catalog, { done: `Loaded "${entry.name}".`, failed: "" });
}

// What came back from a restored session or a loaded build, and what was left out (with why).
export function BuildNotice({ notice, onDismiss }) {
  if (!notice) return null;
  return (
    <div className="prompt-builder-notice">
      <div>
        <p>{notice.message}</p>
        {notice.dropped.length ? (
          <ul>
            {notice.dropped.map((line, index) => <li key={`${index}:${line}`}>{line}</li>)}
          </ul>
        ) : null}
      </div>
      <button aria-label="Dismiss build notice" className="prompt-builder-notice-dismiss" onClick={onDismiss} type="button">
        <Icon.Close size={13} />
      </button>
    </div>
  );
}
